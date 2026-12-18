"""Обучение: expanding window CV внутри train-периода, test не трогаем.

Схема:
    1) данные делятся по времени: train до data.test_split_date, test после;
    2) признаки строятся сразу на всём фрейме — преобразования не «обучаются»
       на данных, а лаги используют только прошлое каждого рейса (утечки нет);
    3) при tuning.enabled optuna подбирает гиперпараметры по tuning.metric на
       тех же фолдах. По умолчанию это f2: F2 фолда на пороге, выбранном на
       OOF предыдущих фолдов. В триалах бустинги идут с ранней остановкой по
       валидационному фолду, отстающие триалы отсекаются после фолдов,
       дефолтные параметры стоят первым триалом, исследование лежит в sqlite
       и продолжается при перезапуске;
    4) лучшие параметры прогоняются CV заново без ранней остановки, с числом
       итераций, пропорциональным размеру обучения фолда. Эти OOF чистые, на
       них подбирается порог политикой threshold.policy (дефолт f2: FN —
       пропущенная задержка — дороже FP);
    5) финальная модель учится на всём train-периоде, число итераций
       масштабируется пропорционально добавленным данным; единственная
       оценка на test — scripts/evaluate.py.

Запуск из корня проекта:
    uv run scripts/train.py
    uv run scripts/train.py model=lgbm tuning.enabled=true tuning.n_trials=20
    uv run scripts/train.py model=lgbm tuning.enabled=true compute.n_threads=4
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
from threadpoolctl import threadpool_limits

from my_research.data.flights import prepare_flights
from my_research.features.build import (
    CATEGORICAL_FEATURES,
    HIGH_CARDINALITY_FEATURES,
    build_feature_frame,
    frame_kwargs,
)
from my_research.metrics import fbeta_at, policy_report, select_threshold
from my_research.models import (
    LIMITED_CARDINALITY_MODELS,
    RAW_FEATURE_MODELS,
    build_model,
    build_preprocessor_from_cfg,
)
from my_research.utils.tracking import flatten_params, setup_mlflow

CAT_COLS = set(CATEGORICAL_FEATURES + HIGH_CARDINALITY_FEATURES)

# Параметр числа итераций у бустингов: ранняя остановка и масштабирование — только им.
ITER_PARAM = {
    "lgbm": "n_estimators", "xgboost": "n_estimators",
    "catboost": "iterations", "histgb": "max_iter",
}


def early_stopping_available(cfg):
    """Ранняя остановка возможна только без пайплайна: ему не передать eval_set.

    Пайплайн получается у линейных моделей и при L8; первым не нужны итерации.
    """
    return (cfg.model.name in ITER_PARAM
            and not cfg.features.get("include_oof_encoding", False))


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


def early_stopping_params(name, rounds):
    """Параметры конструктора, включающие раннюю остановку по eval_set."""
    return {
        "lgbm": {"early_stopping_round": rounds},  # LightGBM >= 4: только параметром модели
        "xgboost": {"early_stopping_rounds": rounds},
        "catboost": {"early_stopping_rounds": rounds},
        "histgb": {"early_stopping": True, "n_iter_no_change": rounds},
    }[name]


def early_stopping_fit_kwargs(name, X_va, y_va):
    """Аргументы fit: валидационный фолд как eval_set."""
    return {
        "lgbm": {"eval_set": [(X_va, y_va)]},
        "xgboost": {"eval_set": [(X_va, y_va)]},
        "catboost": {"eval_set": [(X_va, y_va)]},
        "histgb": {"X_val": X_va, "y_val": y_va},
    }[name]


def best_iteration_of(name, estimator):
    """Число итераций, которое оставила ранняя остановка.

    У библиотек разные соглашения: LightGBM хранит число деревьев, XGBoost и
    CatBoost — индекс с нуля (CatBoost без срабатывания вернёт None —
    остаются все итерации), HistGradientBoosting сам обрезает модель,
    n_iter_ — длина обрезанной.
    """
    if name == "lgbm":
        return int(estimator.best_iteration_)
    if name == "xgboost":
        return int(estimator.best_iteration) + 1
    if name == "catboost":
        best = estimator.get_best_iteration()
        return int(estimator.tree_count_) if best is None else int(best) + 1
    return int(estimator.n_iter_)


def fit_estimator(estimator, X, y, n_threads=None, **fit_kwargs):
    """fit; для моделей на OpenMP (histgb, линейные) потоки ограничиваются здесь."""
    if n_threads:
        with threadpool_limits(limits=int(n_threads)):
            return estimator.fit(X, y, **fit_kwargs)
    return estimator.fit(X, y, **fit_kwargs)


def cv_metric(fold_report, metric):
    """Среднее по фолдам, где метрика посчитана (f2 нет у первого фолда)."""
    values = [f[metric] for f in fold_report if f.get(metric) is not None]
    return float(np.mean(values)) if values else None


def run_cv(cfg, params, X_tr, y_tr, dates_tr, folds, n_sub, cat_features=None,
           early_stopping=False, iterations_ref=None, trial=None):
    """CV по фолдам; возвращает отчёт по фолдам и out-of-fold прогнозы.

    early_stopping — бустинги останавливаются по валидационному фолду. Счёт
    фолда при этом оптимистичен, поэтому так гоняют только триалы тюнинга.
    iterations_ref — (итерации, размер обучения) последнего фолда лучшего
    триала: тогда фолд обучается без ранней остановки, с итерациями,
    пропорциональными своему размеру обучения.
    trial — триал optuna: после каждого фолда сообщается среднее, и отстающие
    триалы отсекаются (MedianPruner).
    """
    name = cfg.model.name
    n_threads = cfg.get("compute", {}).get("n_threads", None)
    metric = cfg.tuning.get("metric", "f2")
    # при tuning.metric=f2 порог фолда — политика f2 на OOF предыдущих фолдов
    threshold_cfg = cfg.get("threshold", {})
    nested_policy = "f2" if metric == "f2" else threshold_cfg.get("policy", "f2")
    fn_cost_ratio = float(threshold_cfg.get("fn_cost_ratio", 2.0))
    # ранняя остановка нужна «сырая» модель: пайплайну (L8) eval_set не передать
    use_es = early_stopping and early_stopping_available(cfg)
    cap = cfg.tuning.get("max_iterations", {}).get(name, None)

    oof_proba, oof_y, fold_report, best_iterations = [], [], [], []
    for i, (v_start, v_end) in enumerate(folds, 1):
        tr = subsample_mask(dates_tr < v_start, n_sub, cfg.experiment.seed + i)
        va = (dates_tr >= v_start) & (dates_tr < v_end)
        fold_params = dict(params or {})
        fit_kwargs = {}
        if iterations_ref:
            ref_iter, ref_rows = iterations_ref
            fold_params[ITER_PARAM[name]] = max(1, round(ref_iter * tr.sum() / ref_rows))
        elif use_es:
            fold_params.update(early_stopping_params(name, cfg.tuning.early_stopping_rounds))
            if cap:
                fold_params.setdefault(ITER_PARAM[name], cap)
            fit_kwargs = early_stopping_fit_kwargs(name, X_tr[va], y_tr[va])
        estimator = make_estimator(cfg, fold_params, cat_features=cat_features)
        fit_estimator(estimator, X_tr[tr], y_tr[tr], n_threads, **fit_kwargs)
        if use_es:
            best_iterations.append(best_iteration_of(name, estimator))
        proba = estimator.predict_proba(X_tr[va])[:, 1]
        row = {
            "valid": f"{v_start:%Y-%m}..{v_end:%Y-%m}",
            "n_valid": int(va.sum()),
            "n_train": int(tr.sum()),
            "roc_auc": round(roc_auc_score(y_tr[va], proba), 4),
            "pr_auc": round(average_precision_score(y_tr[va], proba), 4),
        }
        if iterations_ref:
            row["iterations"] = fold_params[ITER_PARAM[name]]
        if oof_proba:
            # порог — на OOF предыдущих фолдов, счёт фолда без подгонки на нём самом
            t = select_threshold(
                np.concatenate(oof_proba), np.concatenate(oof_y),
                nested_policy, fn_cost_ratio,
            )
            row["threshold"] = round(float(t), 4)
            row["f2"] = round(fbeta_at(proba, y_tr[va], t), 4)
        else:
            row["threshold"], row["f2"] = None, None
        fold_report.append(row)
        oof_proba.append(proba)
        oof_y.append(y_tr[va])
        print(f"fold {i}/{len(folds)} {row['valid']}: roc_auc={row['roc_auc']}, "
              f"pr_auc={row['pr_auc']}, f2={row['f2']}")
        if trial is not None:
            if use_es:
                trial.set_user_attr("best_iterations", list(best_iterations))
            running = cv_metric(fold_report, metric)
            if running is not None:
                trial.report(running, step=i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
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


def run_tuning(cfg, search_cfg, X_tr, y_tr, dates_tr, folds, n_sub, cat_features, out_dir):
    """Исследование optuna; возвращает (лучшие параметры, (итерации, размер обучения))."""
    name = cfg.model.name
    metric = cfg.tuning.get("metric", "f2")
    early_stopping = bool(cfg.tuning.get("early_stopping", True))
    use_es = early_stopping and early_stopping_available(cfg)
    if early_stopping and not use_es:
        print(f"ранняя остановка не применяется: {name} идёт в пайплайне "
              f"или не имеет настраиваемых итераций")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = suggest_params(trial, search_cfg)
        fold_report, _, _ = run_cv(
            cfg, params, X_tr, y_tr, dates_tr, folds, n_sub, cat_features,
            early_stopping=use_es, trial=trial,
        )
        value = cv_metric(fold_report, metric)
        print(f"  trial {trial.number}: cv {metric}={value:.4f} | {params}")
        return value

    out_dir.mkdir(parents=True, exist_ok=True)
    storage_path = out_dir / "study.db"
    if storage_path.exists() and not cfg.tuning.resume:
        storage_path.unlink()
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg.experiment.seed),
        # первые пять триалов идут целиком, дальше отстающие режутся после фолдов
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
        storage=f"sqlite:///{storage_path.resolve()}",
        study_name=name,
        load_if_exists=True,
    )
    trials = study.get_trials(deepcopy=False)
    if not trials:
        # дефолтные параметры — первый триал: видно, дал ли тюнинг что-то относительно них
        defaults = {k: cfg.model.params[k] for k in search_cfg if k in cfg.model.params}
        if defaults:
            study.enqueue_trial(params=defaults)
    remaining = int(cfg.tuning.n_trials) - sum(t.state.is_finished() for t in trials)
    if remaining > 0:
        print(f"optuna: новых триалов {remaining} (завершено ранее: "
              f"{sum(t.state.is_finished() for t in trials)})")
        study.optimize(objective, n_trials=remaining, n_jobs=int(cfg.tuning.n_jobs))

    best_trial = study.best_trial
    trials = study.get_trials(deepcopy=False)
    default = [t for t in trials if t.system_attrs.get("fixed_params")]
    info = {
        "metric": metric,
        "early_stopping": use_es,
        "n_trials": len(trials),
        "n_complete": sum(t.state == optuna.trial.TrialState.COMPLETE for t in trials),
        "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in trials),
        "best_trial": best_trial.number,
        "best_params": dict(best_trial.params),
        "best_cv_score": round(float(study.best_value), 4),
        "default_trial": (
            {"number": default[0].number,
             "score": None if default[0].value is None else round(float(default[0].value), 4),
             "state": default[0].state.name}
            if default else None
        ),
    }
    iterations_ref = None
    best_iterations = best_trial.user_attrs.get("best_iterations", [])
    if use_es and best_iterations:
        # ориентир — последний фолд: у него размер обучения ближе всего к финальному
        last_rows = int(subsample_mask(
            dates_tr < folds[-1][0], n_sub, cfg.experiment.seed + len(folds)
        ).sum())
        iterations_ref = (int(best_iterations[-1]), last_rows)
        info["best_iterations"] = best_iterations
    print(f"лучшие параметры: {info['best_params']} "
          f"(cv {metric}={info['best_cv_score']}, триал {info['best_trial']})")
    return dict(best_trial.params), iterations_ref, info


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
    n_threads = cfg.get("compute", {}).get("n_threads", None)
    folds = expanding_folds(dates_tr, cfg)
    out_dir = Path(cfg.paths.outputs) / cfg.experiment.name

    # подбор гиперпараметров по среднему tuning.metric по фолдам
    best_params, iterations_ref, tuning_info = None, None, None
    if cfg.tuning.enabled:
        search_cfg = cfg.model.get("search")
        if not search_cfg:
            raise ValueError("tuning.enabled=true, а у модели нет секции search")
        best_params, iterations_ref, tuning_info = run_tuning(
            cfg, search_cfg, X_tr, y_tr, dates_tr, folds, n_sub, cat_features, out_dir
        )

    # чистый CV без ранней остановки: эти OOF — база для порога
    fold_report, proba_oof, y_oof = run_cv(
        cfg, best_params, X_tr, y_tr, dates_tr, folds, n_sub, cat_features,
        iterations_ref=iterations_ref,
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

    f2_values = [f["f2"] for f in fold_report if f["f2"] is not None]
    cv = {
        "roc_auc_mean": round(float(np.mean([f["roc_auc"] for f in fold_report])), 4),
        "roc_auc_std": round(float(np.std([f["roc_auc"] for f in fold_report])), 4),
        "pr_auc_mean": round(float(np.mean([f["pr_auc"] for f in fold_report])), 4),
        "pr_auc_std": round(float(np.std([f["pr_auc"] for f in fold_report])), 4),
        "f2_mean": round(float(np.mean(f2_values)), 4) if f2_values else None,
        "f2_std": round(float(np.std(f2_values)), 4) if f2_values else None,
    }
    metrics = {
        "folds": fold_report,
        "cv": cv,
        "oof": {
            "threshold": threshold,
            "policy": threshold_policy,
            "f1": oof_report["f1"],
            "f2": oof_report["f2"],
            "precision": oof_report["precision"],
            "recall": oof_report["recall"],
            "cost_per_1000": oof_report["cost_per_1000"],
        },
    }
    if tuning_info:
        if iterations_ref:
            tuning_info["last_fold_iteration"] = iterations_ref[0]
        metrics["tuning"] = tuning_info

    # финальная модель — на всём train-периоде
    final = subsample_mask(np.ones(len(y_tr), dtype=bool), n_sub, cfg.experiment.seed)
    final_params = dict(best_params) if best_params else None
    if iterations_ref:
        # данных стало больше — итераций пропорционально больше
        scale = float(final.sum()) / iterations_ref[1]
        final_params[ITER_PARAM[cfg.model.name]] = max(1, round(iterations_ref[0] * scale))
        tuning_info["final_iteration"] = final_params[ITER_PARAM[cfg.model.name]]
        tuning_info["iteration_scale"] = round(scale, 4)
    estimator = make_estimator(cfg, final_params, cat_features=cat_features)
    fit_estimator(estimator, X_tr[final], y_tr[final], n_threads)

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
               for m in ("roc_auc", "pr_auc", "f2") if f[m] is not None},
            **{f"cv_{k}": v for k, v in cv.items() if v is not None},
            "oof_f1": metrics["oof"]["f1"],
            "oof_f2": metrics["oof"]["f2"],
            "oof_threshold": threshold,
            **({f"tuned_best_cv_{tuning_info['metric']}": tuning_info["best_cv_score"]}
               if tuning_info else {}),
        })
        for name in ("model.joblib", "metrics.json", "config.yaml",
                     "best_params.yaml", "feature_columns.json"):
            p = out_dir / name
            if p.exists():
                mlflow.log_artifact(str(p))

    print(json.dumps(metrics, indent=2))
    print(f"сохранено: {out_dir}; оценка на test — scripts/evaluate.py")


if __name__ == "__main__":
    main()
