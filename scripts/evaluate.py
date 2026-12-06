"""Финальная оценка на test-периоде — единственное место, где test трогаем.

Порог классификации берём из outputs/<эксперимент>/metrics.json:
он подобран на out-of-fold прогнозах при обучении, test для подбора не используется.

Запуск из корня проекта:
    uv run scripts/evaluate.py
    uv run scripts/evaluate.py model=lgbm
"""

import json
from pathlib import Path

import hydra
import joblib
import mlflow
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from my_research.data.flights import prepare_flights
from my_research.features.build import (
    CATEGORICAL_FEATURES,
    HIGH_CARDINALITY_FEATURES,
    build_feature_frame,
    frame_kwargs,
)
from my_research.models.build import RAW_FEATURE_MODELS
from my_research.utils.tracking import setup_mlflow


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg):
    run_dir = Path(cfg.paths.outputs) / cfg.experiment.name
    estimator = joblib.load(run_dir / "model.joblib")

    threshold = 0.5
    metrics_file = run_dir / "metrics.json"
    if metrics_file.exists():
        threshold = json.loads(metrics_file.read_text()).get("oof", {}).get("threshold", 0.5)
    print(f"модель: {run_dir}/model.joblib | порог из валидации: {threshold}")

    flown = prepare_flights(
        Path(cfg.paths.raw) / cfg.data.raw_file, cfg.data.delay_threshold_min
    )
    X = build_feature_frame(flown, **frame_kwargs(cfg))
    test = (flown.FL_DATE >= cfg.data.test_split_date).to_numpy()
    X, y = X[test], flown["delayed"].to_numpy()[test]

    # деревья на сырых признаках учились на category-dtype — тест должен совпадать
    if cfg.model.name in RAW_FEATURE_MODELS:
        for c in set(CATEGORICAL_FEATURES + HIGH_CARDINALITY_FEATURES) & set(X.columns):
            X[c] = X[c].astype("category")

    proba = estimator.predict_proba(X)[:, 1]
    report = {
        "roc_auc": round(roc_auc_score(y, proba), 4),
        "pr_auc": round(average_precision_score(y, proba), 4),
        "threshold": threshold,
        "f1": round(f1_score(y, (proba >= threshold).astype(int), zero_division=0), 4),
    }
    out = run_dir / "test_report.json"
    out.write_text(json.dumps(report, indent=2))

    setup_mlflow(cfg)
    with mlflow.start_run(run_name=f"{cfg.experiment.name}_test"):
        mlflow.log_params({
            "features": cfg.features.name,
            "model": cfg.model.name,
            "stage": "test",
        })
        mlflow.log_metrics(report)
        mlflow.log_artifact(str(out))

    print(json.dumps(report, indent=2))
    print(f"отчёт: {out}")


if __name__ == "__main__":
    main()
