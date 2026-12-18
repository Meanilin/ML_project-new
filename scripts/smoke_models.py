"""Смок всех моделей из configs/model: fit + predict_proba на подвыборке 3M.

Проверяет, что каждая конфигурация запускается, — не исследование:
один простой сплит по времени, метрики ориентировочные. Матрица:
модели × наборы признаков (L0, L0+новые семейства L9–L11, L8 OOF-encoding,
baseline). С --tune дополнительно прогоняется путь optuna (search-секции
моделей) на 2 триалах.

Запуск:
    uv run scripts/smoke_models.py                     # все модели, ~300k строк
    uv run scripts/smoke_models.py --rows 100000
    uv run scripts/smoke_models.py --models lgbm,histgb
    uv run scripts/smoke_models.py --tune             # + путь подбора гиперпараметров
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import optuna
import pandas as pd
from hydra import compose, initialize_config_dir
from sklearn.metrics import average_precision_score, roc_auc_score

from my_research.data.flights import DELAY_THRESHOLD_MIN, add_target, drop_post_departure
from my_research.features.build import (
    CATEGORICAL_FEATURES,
    HIGH_CARDINALITY_FEATURES,
    build_feature_frame,
    frame_kwargs,
)
from my_research.models import (
    LIMITED_CARDINALITY_MODELS,
    RAW_FEATURE_MODELS,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "raw" / "flights_sample_3m.csv"
ALL_MODELS = [
    "logreg", "sgd", "lgbm", "catboost", "xgboost", "histgb", "extra_trees",
    "random_forest",
]
NEW_FAMILY_FLAGS = {
    "include_origin_congestion": True,   # L9
    "include_flight_history": True,      # L10
    "include_holidays": True,            # L11
}
# Варианты набора признаков: имя → оверрайды cfg.features.
VARIANTS = {
    "L0": {},
    "L0+L9L11": dict(NEW_FAMILY_FLAGS),
    "L8_oof": {"include_oof_encoding": True},
    "baseline": {"name": "baseline"},
}
CAT_COLS = set(CATEGORICAL_FEATURES + HIGH_CARDINALITY_FEATURES)


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_smoke", ROOT / "scripts" / "train.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


train_mod = _load_train_module()
make_estimator = train_mod.make_estimator
suggest_params = train_mod.suggest_params


def load_smoke_flights(rows):
    raw = pd.read_csv(RAW_FILE, nrows=rows, parse_dates=["FL_DATE"])
    return add_target(drop_post_departure(raw), DELAY_THRESHOLD_MIN)


def compose_cfg(model):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return compose(config_name="config", overrides=[f"model={model}"])


def split_mask(flown, train_frac):
    dates = pd.to_datetime(flown.FL_DATE)
    boundary = dates.quantile(train_frac)
    return (dates < boundary).to_numpy(), (dates >= boundary).to_numpy()


def prepare_variant(cfg, flown):
    """Фрейм и cat_features по флагам cfg.features (как в train.py)."""
    X = build_feature_frame(flown, **frame_kwargs(cfg))
    return X


def cast_for_model(cfg, X):
    """Кастинг/срез под модель (как в train.py): копия фрейма + список категорий."""
    model_name = cfg.model.name
    X = X.copy()
    raw_features = model_name in RAW_FEATURE_MODELS
    cat_features = sorted(CAT_COLS & set(X.columns)) if raw_features else None
    if raw_features:
        for c in CAT_COLS & set(X.columns):
            X[c] = X[c].astype("category")
    if model_name in LIMITED_CARDINALITY_MODELS:
        # как в train.py: histgb не берёт категории с кардинальностью > 255
        drop = [c for c in cat_features or [] if X[c].nunique() > 255]
        drop += [c for c in set(HIGH_CARDINALITY_FEATURES) & set(X.columns)
                 if c not in drop]
        X = X.drop(columns=drop)
        cat_features = [c for c in cat_features if c not in drop]
        if cfg.features.get("include_oof_encoding", False):
            cfg.features.include_oof_encoding = False  # ключи TE выброшены вместе с ORIGIN
    return X, cat_features


def fit_predict(cfg, X, y, tr, va, cat_features, params=None):
    estimator = make_estimator(cfg, params, cat_features=cat_features)
    estimator.fit(X[tr], y[tr])
    return estimator.predict_proba(X[va])[:, 1]


def run_smoke(models, variants, rows, train_frac, tune):
    flown = load_smoke_flights(rows)
    print(f"строк: {len(flown):,} ({flown.FL_DATE.min():%Y-%m-%d}.."
          f"{flown.FL_DATE.max():%Y-%m-%d}), доля задержанных {flown.delayed.mean():.3f}")
    tr, va = split_mask(flown, train_frac)
    y = flown["delayed"].to_numpy()
    print(f"train {tr.sum():,} / valid {va.sum():,}")
    assert y[tr].sum() > 0 and y[va].sum() > 0, "в сплите должен быть оба класса"

    failures = []
    # фрейм зависит только от варианта, не от модели — строим один раз
    frames = {}
    for variant in variants:
        cfg0 = compose_cfg(models[0])
        for key, value in VARIANTS[variant].items():
            cfg0.features[key] = value
        t0 = time.time()
        frames[variant] = prepare_variant(cfg0, flown)
        print(f"фрейм {variant}: {frames[variant].shape} ({time.time() - t0:.0f}с)",
              flush=True)

    for model in models:
        for variant in variants:
            cfg = compose_cfg(model)
            for key, value in VARIANTS[variant].items():
                cfg.features[key] = value
            t0 = time.time()
            label = f"{model}/{variant}"
            try:
                X, cat_features = cast_for_model(cfg, frames[variant])
                proba = fit_predict(cfg, X, y, tr, va, cat_features)
                roc = roc_auc_score(y[va], proba)
                pr = average_precision_score(y[va], proba)
                # порог по OOF-политике дефолта (f2) — смок и этого пути
                threshold = train_mod.select_threshold(proba, y[va], "f2", 2.0)
                report = train_mod.policy_report(proba, y[va], threshold)
                f2 = (5 * report["precision"] * report["recall"]
                      / max(4 * report["precision"] + report["recall"], 1e-12))
                print(f"  [OK] {label}: f2={f2:.4f} roc_auc={roc:.3f} pr_auc={pr:.3f} "
                      f"порог={threshold:.2f} prec={report['precision']:.2f} "
                      f"rec={report['recall']:.2f} ({time.time() - t0:.0f}с, "
                      f"фичей {X.shape[1]})", flush=True)
            except Exception as exc:  # noqa: BLE001 — смок ловит всё и репортит
                failures.append(label)
                print(f"  [FAIL] {label}: {type(exc).__name__}: {exc} "
                      f"({time.time() - t0:.0f}с)", flush=True)

            if tune and variant == variants[0]:
                t0 = time.time()
                try:
                    X_t, cat_t = cast_for_model(cfg, frames[variant])
                    tune_result = smoke_tune(cfg, X_t, y, tr, va, cat_t)
                    print(f"  [OK] {label}/tune: {tune_result} "
                          f"({time.time() - t0:.0f}с)", flush=True)
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"{label}/tune")
                    print(f"  [FAIL] {label}/tune: {type(exc).__name__}: {exc}",
                          flush=True)

    print(f"\nитог: {len(failures)} падений из "
          f"{len(models) * len(variants) + (len(models) if tune else 0)} проверок")
    if failures:
        print("упавшие:", ", ".join(failures))
        return 1
    return 0


def smoke_tune(cfg, X, y, tr, va, cat_features, n_trials=2):
    """Путь optuna: search-секция модели на 2 триалах."""
    search_cfg = cfg.model.get("search")
    if not search_cfg:
        return "нет search (для тюнинга не готова — осознанно)"
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = suggest_params(trial, search_cfg)
        proba = fit_predict(cfg, X, y, tr, va, cat_features, params)
        return float(roc_auc_score(y[va], proba))

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=n_trials)
    return (f"лучший trial roc_auc={study.best_value:.4f} из {n_trials}, "
            f"параметры {dict(study.best_params)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=",".join(ALL_MODELS))
    parser.add_argument("--variants", default=",".join(VARIANTS),
                        help="через запятую, напр. L0,L8_oof")
    parser.add_argument("--rows", type=int, default=300000)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--tune", action="store_true",
                        help="дополнительно смок optuna-путь (2 триала)")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    sys.exit(run_smoke(models, variants, args.rows, args.train_frac, args.tune))


if __name__ == "__main__":
    main()
