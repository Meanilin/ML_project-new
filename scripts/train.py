"""Обучение: expanding window CV внутри train-периода, test не трогаем.

Схема:
    1) данные делятся по времени: train до data.test_split_date, test после;
    2) признаки строятся сразу на всём фрейме — преобразования не «обучаются»
       на данных, а лаги используют только прошлое каждого рейса (утечки нет);
    3) внутри train-периода — expanding window по validation.*;
    4) порог F1 подбирается на out-of-fold прогнозах, не на test;
    5) финальная модель учится на всём train-периоде; единственная оценка на
       test — scripts/evaluate.py.

Запуск из корня проекта:
    uv run scripts/train.py
    uv run scripts/train.py model=lgbm
    uv run scripts/train.py data.train_subsample=1000000
"""

import json
from pathlib import Path

import hydra
import joblib
import mlflow
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from my_research.data.flights import prepare_flights
from my_research.features.build import (
    CATEGORICAL_FEATURES,
    HIGH_CARDINALITY_FEATURES,
    build_feature_frame,
)
from my_research.models import build_model, build_preprocessor_from_cfg
from my_research.utils.tracking import flatten_params, setup_mlflow

CAT_COLS = set(CATEGORICAL_FEATURES + HIGH_CARDINALITY_FEATURES)


def make_estimator(cfg):
    """Пайплайн с препроцессором для линейных, сырая модель для деревьев."""
    preprocessor = build_preprocessor_from_cfg(cfg)
    if preprocessor is None:
        return build_model(cfg)
    return Pipeline([("prep", preprocessor), ("clf", build_model(cfg))])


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


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg):
    flown = prepare_flights(
        Path(cfg.paths.raw) / cfg.data.raw_file, cfg.data.delay_threshold_min
    )
    print(f"рейсов: {len(flown):,}, доля задержанных {flown.delayed.mean():.3f}")

    X = build_feature_frame(flown, cfg.features.name, cfg.features.get("include_lags", False))
    y = flown["delayed"].to_numpy()

    if build_preprocessor_from_cfg(cfg) is None:
        for c in CAT_COLS & set(X.columns):
            X[c] = X[c].astype("category")

    test = (flown.FL_DATE >= cfg.data.test_split_date).to_numpy()
    X_tr, y_tr = X[~test], y[~test]
    dates_tr = flown.FL_DATE.to_numpy()[~test]
    print(f"train-период: {len(y_tr):,} | test-период: {test.sum():,} (не оцениваем) "
          f"| признаков: {X.shape[1]}")

    n_sub = cfg.data.train_subsample
    folds = expanding_folds(dates_tr, cfg)

    oof_proba, oof_y, fold_report = [], [], []
    for i, (v_start, v_end) in enumerate(folds, 1):
        tr = subsample_mask(dates_tr < v_start, n_sub, cfg.experiment.seed + i)
        va = (dates_tr >= v_start) & (dates_tr < v_end)
        estimator = make_estimator(cfg)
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

    # порог подбираем на out-of-fold прогнозах — все они вне обучения своих моделей
    proba_oof = np.concatenate(oof_proba)
    y_oof = np.concatenate(oof_y)
    thresholds = np.linspace(0.05, 0.95, 181)
    f1 = [f1_score(y_oof, (proba_oof >= t).astype(int), zero_division=0) for t in thresholds]
    threshold = round(float(thresholds[int(np.argmax(f1))]), 2)

    cv = {
        "roc_auc_mean": round(float(np.mean([f["roc_auc"] for f in fold_report])), 4),
        "roc_auc_std": round(float(np.std([f["roc_auc"] for f in fold_report])), 4),
        "pr_auc_mean": round(float(np.mean([f["pr_auc"] for f in fold_report])), 4),
        "pr_auc_std": round(float(np.std([f["pr_auc"] for f in fold_report])), 4),
    }
    metrics = {
        "folds": fold_report,
        "cv": cv,
        "oof": {"threshold": threshold, "f1": round(max(f1), 4)},
    }

    # финальная модель — на всём train-периоде
    final = subsample_mask(np.ones(len(y_tr), dtype=bool), n_sub, cfg.experiment.seed)
    estimator = make_estimator(cfg)
    estimator.fit(X_tr[final], y_tr[final])

    out_dir = Path(cfg.paths.outputs) / cfg.experiment.name
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))

    setup_mlflow(cfg)
    with mlflow.start_run(run_name=cfg.experiment.name):
        mlflow.log_params(flatten_params(cfg))
        mlflow.log_metrics({
            **{f"fold_{i}_{m}": f[m] for i, f in enumerate(fold_report, 1)
               for m in ("roc_auc", "pr_auc")},
            **{f"cv_{k}": v for k, v in cv.items()},
            "oof_f1": metrics["oof"]["f1"],
            "oof_threshold": threshold,
        })
        for name in ("model.joblib", "metrics.json", "config.yaml"):
            mlflow.log_artifact(str(out_dir / name))

    print(json.dumps(metrics, indent=2))
    print(f"сохранено: {out_dir}; оценка на test — scripts/evaluate.py")


if __name__ == "__main__":
    main()
