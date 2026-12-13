"""Обучение: expanding window CV внутри train-периода, test не трогаем.

Схема:
    1) данные делятся по времени: train до data.test_split_date, test после;
    2) признаки строятся сразу на всём фрейме — преобразования не «обучаются»
       на данных, а лаги используют только прошлое каждого рейса (утечки нет);
    3) при tuning.enabled optuna подбирает гиперпараметры по среднему
       tuning.metric тех же фолдов (по умолчанию PR-AUC);
       пространство поиска — секция search в model/*.yaml;
    4) порог подбирается на out-of-fold прогнозах политикой threshold.policy
       (дефолт f2: FN — пропущенная задержка — дороже FP), не на test;
    5) финальная модель учится на всём train-периоде; единственная оценка на
       test — scripts/evaluate.py.

Запуск из корня проекта:
    uv run scripts/train.py
    uv run scripts/train.py model=lgbm tuning.enabled=true tuning.n_trials=20
    uv run scripts/train.py data.train_subsample=1000000
"""

import json
from pathlib import Path

import hydra
import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from my_research.data.flights import prepare_flights
from my_research.features.build import (
    CATEGORICAL_FEATURES,
    HIGH_CARDINALITY_FEATURES,
    build_feature_frame,
    frame_kwargs,
)
from my_research.metrics import policy_report, select_threshold
from my_research.models import (
    LIMITED_CARDINALITY_MODELS,
    RAW_FEATURE_MODELS,
    build_model,
    build_preprocessor_from_cfg,
)
from my_research.utils.tracking import flatten_params, setup_mlflow

CAT_COLS = set(CATEGORICAL_FEATURES + HIGH_CARDINALITY_FEATURES)


def make_estimator(cfg, params=None, cat_features=None):
    """Пайплайн с препроцессором для линейных, сырая модель для деревьев."""
    preprocessor = build_preprocessor_from_cfg(cfg)
    model = build_model(cfg, params, cat_features=cat_features)
    if preprocessor is None:
        return model
    return Pipeline([("prep", preprocessor), ("clf", model)])


def load_or_build_frame(cfg):
    """(X, y, FL_DATE) с кэшем собранного фрейма.

    Фрейм детерминирован конфигом признаков и не зависит от модели, а на
    полном 30M строится десятки минут; train и evaluate строят одно и то же —
    при data.frame_cache первый прогон пишет parquet, второй читает. Путь
    кэша должен соответствовать raw_file и features.* (старый кэш при других
    флагах — ошибка эксперимента, удаляется вручную).
    """
    cache = cfg.data.get("frame_cache", None)
    if cache and Path(cache).exists():
        blob = pd.read_parquet(cache)
        return (
            blob.drop(columns=["delayed", "FL_DATE"]),
            blob["delayed"].to_numpy(),
            blob["FL_DATE"],
        )
    read_columns = cfg.data.get("read_columns", None)
    flown = prepare_flights(
        Path(cfg.paths.raw) / cfg.data.raw_file,
        cfg.data.delay_threshold_min,
        usecols=list(read_columns) if read_columns else None,
    )
    X = build_feature_frame(flown, **frame_kwargs(cfg))
    y = flown["delayed"].to_numpy()
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        pd.concat([X, flown[["delayed", "FL_DATE"]].copy()], axis=1).to_parquet(cache)
    return X, y, flown["FL_DATE"]


def expanding_folds(dates, cfg):
    """Границы фолдов (начало, конец) валидационных окон внутри train-периода."""
    first = pd.Timestamp(dates.min())
    anchor = pd.Timestamp(first.year, first.month, 1)
    split = pd.Timestamp(cfg.data.test_split_date)
    start = anchor + pd.DateOffset(months=cfg.validation.initial_train_months)
    step = cfg.validation.step_months
    folds = []
    while start < split:
        end = min(start + pd.DateOffset(months=step), split)
        folds.append((start, end))
        start = end
    return folds


def subsample_mask(mask, n, seed):
    """Прореживает True-позиции маски до n элементов (для быстрых прогонов)."""
    if not n:
        return mask
    rng = np.random.default_rng(seed)
    chosen = rng.choice(np.flatnonzero(mask), min(n, int(mask.sum())), replace=False)
    thin = np.zeros(len(mask), dtype=bool)
    thin[chosen] = True
    return mask & thin


def run_cv(cfg, params, X_tr, y_tr, dates_tr, folds, n_sub, cat_features=None):
    """CV по фолдам; возвращает отчёт по фолдам и out-of-fold прогнозы."""
    oof_proba, oof_y, fold_report = [], [], []
    for i, (v_start, v_end) in enumerate(folds, 1):
        tr = subsample_mask(dates_tr < v_start, n_sub, cfg.experiment.seed + i)
        va = (dates_tr >= v_start) & (dates_tr < v_end)
        estimator = make_estimator(cfg, params, cat_features=cat_features)
        estimator.fit(X_tr[tr], y_tr[tr])
        proba = estimator.predict_proba(X_tr[va])[:, 1]
        oof_proba.append(proba)
        oof_y.append(y_tr[va])
        fold_report.append({
            "valid": f"{v_start:%Y-%m}..{v_end:%Y-%m}",
            "n_valid": int(va.sum()),
            "roc_auc": round(roc_auc_score(y_tr[va], proba), 4),
            "pr_auc": round(average_precision_score(y_tr[va], proba), 4),
        })
        print(f"fold {i}/{len(folds)} {fold_report[-1]['valid']}: "
              f"roc_auc={fold_report[-1]['roc_auc']}, pr_auc={fold_report[-1]['pr_auc']}")
    return fold_report, np.concatenate(oof_proba), np.concatenate(oof_y)


def suggest_params(trial, search_cfg):
    """Пробует параметры из пространства поиска: type=categorical|int|float (+log)."""
    params = {}
    for name, spec in search_cfg.items():
        kind = spec["type"]
        if kind == "categorical":
            params[name] = trial.suggest_categorical(name, list(spec["choices"]))
        elif kind == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"],
                                             log=bool(spec.get("log", False)))
        elif kind == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"],
                                               log=bool(spec.get("log", False)))
        else:
            raise ValueError(f"Неизвестный тип поиска: {kind!r}")
    return params


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg):
    X, y, dates_all = load_or_build_frame(cfg)
    print(f"рейсов: {len(y):,}, доля задержанных {y.mean():.3f}")

    # сырые модели едят category-dtype и без препроцессора, и с L8
    # (тогда препроцессор — только PairTargetEncoder, категории те же)
    raw_features = cfg.model.name in RAW_FEATURE_MODELS
    cat_features = sorted(CAT_COLS & set(X.columns)) if raw_features else None
    if raw_features:
        for c in CAT_COLS & set(X.columns):
            X[c] = X[c].astype("category")
    if cfg.model.name in LIMITED_CARDINALITY_MODELS:
        # histgb: у sklearn лимит 255 категорий; route (тысячи), ORIGIN/DEST (380)
        # и города (363) не влезают — убираем всё, что больше лимита
        drop = [c for c in cat_features or [] if X[c].nunique() > 255]
        drop += [c for c in set(HIGH_CARDINALITY_FEATURES) & set(X.columns)
                 if c not in drop]
        X = X.drop(columns=drop)
        cat_features = [c for c in cat_features if c not in drop]
        if cfg.features.get("include_oof_encoding", False):
            # обе OOF-пары target-encoding построены на ORIGIN, который только
            # что выброшен по лимиту кардинальности — L8 для histgb вырожден
            cfg.features.include_oof_encoding = False
            print("histgb: include_oof_encoding отключён — ключи TE (ORIGIN) "
                  "выброшены по лимиту 255 категорий")

    test = (dates_all >= cfg.data.test_split_date).to_numpy()
    X_tr, y_tr = X[~test], y[~test]
    dates_tr = dates_all.to_numpy()[~test]
    print(f"train-период: {len(y_tr):,} | test-период: {test.sum():,} (не оцениваем) "
          f"| признаков: {X.shape[1]}")

    n_sub = cfg.data.train_subsample
    folds = expanding_folds(dates_tr, cfg)

    # подбор гиперпараметров: критерий — средний по фолдам tuning.metric
    # (PR-AUC по умолчанию: редкий класс, лучше согласован со стоимостью FN)
    best_params = None
    if cfg.tuning.enabled:
        search_cfg = cfg.model.get("search")
        if not search_cfg:
            raise ValueError("tuning.enabled=true, а у модели нет секции search")
        tuning_metric = cfg.tuning.get("metric", "pr_auc")
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            params = suggest_params(trial, search_cfg)
            fold_report, _, _ = run_cv(
                cfg, params, X_tr, y_tr, dates_tr, folds, n_sub, cat_features
            )
            value = float(np.mean([f[tuning_metric] for f in fold_report]))
            print(f"  trial {trial.number}: cv {tuning_metric}={value:.4f} | {params}")
            return value

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=cfg.experiment.seed),
        )
        study.optimize(objective, n_trials=cfg.tuning.n_trials)
        best_params = dict(study.best_params)
        print(f"лучшие параметры: {best_params} (cv {tuning_metric}={study.best_value:.4f})")

    fold_report, proba_oof, y_oof = run_cv(
        cfg, best_params, X_tr, y_tr, dates_tr, folds, n_sub, cat_features
    )

    # порог подбираем на out-of-fold прогнозах политикой из конфига
    # (см. outputs/metric_research/report.md); все OOF вне обучения своих моделей
    threshold_cfg = cfg.get("threshold", {})
    threshold_policy = threshold_cfg.get("policy", "f2")
    threshold = round(
        select_threshold(
            proba_oof, y_oof, threshold_policy,
            float(threshold_cfg.get("fn_cost_ratio", 2.0)),
        ),
        2,
    )
    oof_report = policy_report(proba_oof, y_oof, threshold)

    cv = {
        "roc_auc_mean": round(float(np.mean([f["roc_auc"] for f in fold_report])), 4),
        "roc_auc_std": round(float(np.std([f["roc_auc"] for f in fold_report])), 4),
        "pr_auc_mean": round(float(np.mean([f["pr_auc"] for f in fold_report])), 4),
        "pr_auc_std": round(float(np.std([f["pr_auc"] for f in fold_report])), 4),
    }
    metrics = {
        "folds": fold_report,
        "cv": cv,
        "oof": {
            "threshold": threshold,
            "policy": threshold_policy,
            "f1": oof_report["f1"],
            "precision": oof_report["precision"],
            "recall": oof_report["recall"],
            "cost_per_1000": oof_report["cost_per_1000"],
        },
    }
    if best_params:
        metrics["tuning"] = {
            "n_trials": cfg.tuning.n_trials,
            "best_params": best_params,
            "best_cv_roc_auc": round(float(study.best_value), 4),
        }

    # финальная модель — на всём train-периоде
    final = subsample_mask(np.ones(len(y_tr), dtype=bool), n_sub, cfg.experiment.seed)
    estimator = make_estimator(cfg, best_params, cat_features=cat_features)
    estimator.fit(X_tr[final], y_tr[final])

    out_dir = Path(cfg.paths.outputs) / cfg.experiment.name
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    # колонки после срезов под модель (histgb: кардинальность > 255 и т.п.) —
    # evaluate.py строит тот же фрейм и воспроизводит срез по этому списку
    (out_dir / "feature_columns.json").write_text(json.dumps(list(X.columns)))
    if best_params:
        (out_dir / "best_params.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(best_params)))

    setup_mlflow(cfg)
    with mlflow.start_run(run_name=cfg.experiment.name):
        log_data = {**flatten_params(cfg)}
        if best_params:
            log_data.update({f"tuned_{k}": v for k, v in best_params.items()})
        mlflow.log_params(log_data)
        mlflow.log_metrics({
            **{f"fold_{i}_{m}": f[m] for i, f in enumerate(fold_report, 1)
               for m in ("roc_auc", "pr_auc")},
            **{f"cv_{k}": v for k, v in cv.items()},
            "oof_f1": metrics["oof"]["f1"],
            "oof_threshold": threshold,
        })
        if best_params:
            mlflow.log_metric("tuned_best_cv_roc_auc", metrics["tuning"]["best_cv_roc_auc"])
        for name in ("model.joblib", "metrics.json", "config.yaml",
                     "best_params.yaml", "feature_columns.json"):
            p = out_dir / name
            if p.exists():
                mlflow.log_artifact(str(p))

    print(json.dumps(metrics, indent=2))
    print(f"сохранено: {out_dir}; оценка на test — scripts/evaluate.py")


if __name__ == "__main__":
    main()
