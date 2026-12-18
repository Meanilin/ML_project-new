"""Финальная оценка на test-периоде — единственное место, где test трогаем.

Порог классификации берём из outputs/<эксперимент>/metrics.json:
он подобран на out-of-fold прогнозах при обучении, test для подбора не используется.

Запуск из корня проекта:
    uv run scripts/evaluate.py
    uv run scripts/evaluate.py model=lgbm
"""

import importlib.util
import json
import sys
from pathlib import Path

import hydra
import joblib
import mlflow
from sklearn.metrics import average_precision_score, roc_auc_score

from my_research.features.build import (
    CATEGORICAL_FEATURES,
    HIGH_CARDINALITY_FEATURES,
)
from my_research.metrics import policy_report
from my_research.models.build import RAW_FEATURE_MODELS
from my_research.utils.tracking import setup_mlflow

ROOT = Path(__file__).resolve().parent.parent


def _load_train_module():
    """train.py как модуль: переиспользуем load_or_build_frame (и кэш фрейма)."""
    spec = importlib.util.spec_from_file_location("train_evaluate", ROOT / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg):
    run_dir = Path(cfg.paths.outputs) / cfg.experiment.name
    estimator = joblib.load(run_dir / "model.joblib")

    threshold = 0.5
    metrics_file = run_dir / "metrics.json"
    if metrics_file.exists():
        threshold = json.loads(metrics_file.read_text()).get("oof", {}).get("threshold", 0.5)
    print(f"модель: {run_dir}/model.joblib | порог из валидации: {threshold}")

    train_mod = _load_train_module()
    X_all, y_all, dates = train_mod.load_or_build_frame(cfg)
    test = (dates >= cfg.data.test_split_date).to_numpy()
    X, y = X_all[test], y_all[test]

    # колонки после срезов при обучении (например, кардинальность > 255 у histgb)
    columns_file = run_dir / "feature_columns.json"
    if columns_file.exists():
        X = X[json.loads(columns_file.read_text())]

    # деревья на сырых признаках учились на category-dtype — тест должен совпадать
    if cfg.model.name in RAW_FEATURE_MODELS:
        for c in set(CATEGORICAL_FEATURES + HIGH_CARDINALITY_FEATURES) & set(X.columns):
            X[c] = X[c].astype("category")

    proba = estimator.predict_proba(X)[:, 1]
    at_threshold = policy_report(proba, y, threshold)
    report = {
        "roc_auc": round(roc_auc_score(y, proba), 4),
        "pr_auc": round(average_precision_score(y, proba), 4),
        "threshold": at_threshold["threshold"],
        "f1": at_threshold["f1"],
        "f2": at_threshold["f2"],
        "precision": at_threshold["precision"],
        "recall": at_threshold["recall"],
        # cost_per_1000[r] = (FP + r*FN)*1000/n: цена пропущенной задержки
        # в r единицах цены ложной тревоги (FN дороже FP)
        "cost_per_1000": at_threshold["cost_per_1000"],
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
        # cost_per_1000 — словарь по r: в mlflow пишем плоско, в json — как есть
        flat = {k: v for k, v in report.items() if not isinstance(v, dict)}
        flat.update({
            f"cost_per_1000_r{ratio}": cost
            for ratio, cost in report["cost_per_1000"].items()
        })
        mlflow.log_metrics(flat)
        mlflow.log_artifact(str(out))

    print(json.dumps(report, indent=2))
    print(f"отчёт: {out}")


if __name__ == "__main__":
    main()
