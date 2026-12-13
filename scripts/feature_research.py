"""Харнесс исследования семейств признаков L1–L11 (add-one к L0).

Переиспользует prepare_flights, build_feature_frame, build_preprocessor
(через make_estimator/build_preprocessor_from_cfg), expanding_folds и run_cv
из scripts/train.py — фолды и метрики не переписываются.

Фрейм-суперсет (все семейства L1–L7 одним проходом build_feature_frame)
режется на варианты: семейства независимы (аддитивные колонки), поэтому
срез тождествен отдельному build_feature_frame с одним флагом. Срезы
кэшируются в outputs/feature_research/cache/FAMILY.parquet.
L8 колонок во фрейме не имеет — её добавляет PairTargetEncoder в пайплайне
(fit только на train-фолде, см. features/build.py).

Запуск:
    uv run scripts/feature_research.py --model logreg
    uv run scripts/feature_research.py --model lgbm
    uv run scripts/feature_research.py --model lgbm --no-include-lags
    uv run scripts/feature_research.py --report
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir

from my_research.data.flights import prepare_flights
from my_research.features.build import (
    ALL_FEATURES,
    CALENDAR_CATEGORICAL_FEATURES,
    CATEGORICAL_FEATURES,
    FAMILY_FEATURES,
    HIGH_CARDINALITY_FEATURES,
    LAG_FEATURES,
    RELATION_CATEGORICAL_FEATURES,
    build_feature_frame,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "feature_research"
CACHE_DIR = OUT_DIR / "cache"
RAW_FILE = ROOT / "data" / "raw" / "flights_sample_3m.csv"

FAMILIES = {
    "L0": None,
    "L1_short": "include_short_lags",
    "L2_long": "include_long_lags",
    "L3_route": "include_route_lags",
    "L4_seasonal": "include_seasonal_lags",
    "L5_congestion": "include_dest_congestion",
    "L6_relations": "include_relations",
    "L7_calendar": "include_calendar",
    "L8_oof": "include_oof_encoding",
    "L9_origin_congestion": "include_origin_congestion",
    "L10_flight_history": "include_flight_history",
    "L11_holidays": "include_holidays",
}
FRAME_FLAGS = [
    "include_short_lags", "include_long_lags", "include_route_lags",
    "include_seasonal_lags", "include_dest_congestion",
    "include_relations", "include_calendar",
    "include_origin_congestion", "include_flight_history", "include_holidays",
]
CAT_COLS = set(
    CATEGORICAL_FEATURES + HIGH_CARDINALITY_FEATURES
    + RELATION_CATEGORICAL_FEATURES + CALENDAR_CATEGORICAL_FEATURES
)
VERDICT_SUFFICIENT = "достаточно оснований"
VERDICT_USELESS = "бесполезно"
VERDICT_MORE = "нужны доп. исследования"


def _load_train_module():
    spec = importlib.util.spec_from_file_location("train_research", ROOT / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


train_mod = _load_train_module()
expanding_folds = train_mod.expanding_folds
run_cv = train_mod.run_cv


def compose_cfg(model):
    config_dir = str(ROOT / "configs")
    with initialize_config_dir(config_dir=config_dir, version_base="1.3"):
        return compose(config_name="config", overrides=[f"model={model}"])


def set_variant_flags(cfg, family, include_lags):
    cfg.features.include_lags = include_lags
    for flag in FRAME_FLAGS + ["include_oof_encoding"]:
        cfg.features[flag] = False
    flag = FAMILIES[family]
    if flag is not None:
        cfg.features[flag] = True


def variant_columns(family, include_lags):
    cols = list(ALL_FEATURES) if include_lags else [
        c for c in ALL_FEATURES if c not in set(LAG_FEATURES)
    ]
    flag = FAMILIES[family]
    if flag in FAMILY_FEATURES:
        cols = cols + FAMILY_FEATURES[flag]
    return cols


def cache_path(family, include_lags):
    suffix = "" if include_lags else "_nolags"
    return CACHE_DIR / f"{family}{suffix}.parquet"


def ensure_family_frames(flown, families, include_lags, force_rebuild):
    """Фреймы вариантов из кэша; недостающие — срезы одного суперсета."""
    missing = [
        f for f in families
        if force_rebuild or not cache_path(f, include_lags).exists()
    ]
    if not missing:
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"cache: строю суперсет фрейма (все семейства L1–L7) для {missing}…", flush=True)
    superset = build_feature_frame(
        flown, feature_set="full", include_lags=True,
        **{flag: True for flag in FRAME_FLAGS},
    )
    print(f"cache: суперсет {superset.shape} за {time.time() - t0:.0f}с", flush=True)
    for family in missing:
        cols = variant_columns(family, include_lags)
        cols = [c for c in cols if c in superset.columns]
        path = cache_path(family, include_lags)
        superset[cols].to_parquet(path)
        print(f"cache: {path} {tuple(superset[cols].shape)}", flush=True)
    del superset


def load_family_frame(family, include_lags, smoke_frame):
    if smoke_frame is not None:
        cols = variant_columns(family, include_lags)
        return smoke_frame[[c for c in cols if c in smoke_frame.columns]].copy()
    return pd.read_parquet(cache_path(family, include_lags))


def summarise_folds(fold_report):
    pr = np.array([f["pr_auc"] for f in fold_report], dtype=float)
    roc = np.array([f["roc_auc"] for f in fold_report], dtype=float)
    return {
        "folds": fold_report,
        "pr_auc_mean": round(float(pr.mean()), 4) if len(pr) else None,
        "pr_auc_std": round(float(pr.std()), 4) if len(pr) else None,
        "roc_auc_mean": round(float(roc.mean()), 4) if len(roc) else None,
        "roc_auc_std": round(float(roc.std()), 4) if len(roc) else None,
    }


def run_matrix(models, families, include_lags, smoke_rows, max_folds, force_rebuild):
    flown = prepare_flights(RAW_FILE, 15.0)
    print(f"рейсов: {len(flown):,} | delayed {flown.delayed.mean():.3f}", flush=True)

    smoke_frame = None
    if smoke_rows:
        idx = np.unique(np.linspace(0, len(flown) - 1, smoke_rows).astype(int))
        sub = flown.iloc[idx].copy()
        smoke_frame = build_feature_frame(
            sub, feature_set="full", include_lags=True,
            **{flag: True for flag in FRAME_FLAGS},
        )
        flown = sub
        print(f"smoke: {smoke_rows} строк, фрейм {smoke_frame.shape}", flush=True)
    else:
        ensure_family_frames(flown, families, include_lags, force_rebuild)

    results_path = OUT_DIR / ("results_smoke.json" if smoke_rows else "results.json")
    results = {}
    if results_path.exists() and not smoke_rows:
        results = json.loads(results_path.read_text())
    top_key = None if include_lags else "control_no_include_lags"
    section = results if top_key is None else results.setdefault(top_key, {})
    section.setdefault("protocol", {
        "include_lags": include_lags,
        "models": models,
        "families": families,
        "smoke_rows": smoke_rows,
        "max_folds": max_folds,
    })

    y_all = flown["delayed"].to_numpy()
    for model in models:
        cfg = compose_cfg(model)
        is_raw = model == "lgbm"
        folds = expanding_folds(flown.FL_DATE.to_numpy(), cfg)
        if max_folds:
            folds = folds[:max_folds]
        section["protocol"]["folds"] = [
            f"{s:%Y-%m}..{e:%Y-%m}" for s, e in folds
        ]
        test = (flown.FL_DATE >= cfg.data.test_split_date).to_numpy()
        dates_tr = flown.FL_DATE.to_numpy()[~test]
        n_sub = cfg.data.train_subsample or None

        for family in families:
            set_variant_flags(cfg, family, include_lags)
            t0 = time.time()
            print(f"[{model}] {family} (include_lags={include_lags})…", flush=True)
            X = load_family_frame(family, include_lags, smoke_frame)
            cat_features = None
            if is_raw:
                for c in CAT_COLS & set(X.columns):
                    X[c] = X[c].astype("category")
                cat_features = sorted(CAT_COLS & set(X.columns))
            X_tr, y_tr = X[~test], y_all[~test]
            fold_report, _, _ = run_cv(cfg, None, X_tr, y_tr, dates_tr, folds, n_sub, cat_features)
            section.setdefault(family, {})[model] = summarise_folds(fold_report)
            print(
                f"[{model}] {family}: pr_auc_mean="
                f"{section[family][model]['pr_auc_mean']} "
                f"roc_auc_mean={section[family][model]['roc_auc_mean']} "
                f"({time.time() - t0:.0f}с)",
                flush=True,
            )
            del X, X_tr
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"сохранено: {results_path}")
    return results


def family_deltas(results, family, model, section=None):
    section = results if section is None else section
    base = section["L0"][model]["folds"]
    var = section[family][model]["folds"]
    return np.array(
        [v["pr_auc"] - b["pr_auc"] for v, b in zip(var, base, strict=True)], dtype=float
    )


def classify(deltas_by_model):
    """Вердикт шага 5 по per-fold Δ PR-AUC (variant − L0) по обеим моделям."""
    n_folds = {m: len(d) for m, d in deltas_by_model.items()}
    if 3 > min(n_folds.values(), default=0):
        return VERDICT_MORE
    means = {m: float(np.mean(d)) for m, d in deltas_by_model.items()}
    all_deltas = np.concatenate(list(deltas_by_model.values()))
    same_sign = bool(np.all(all_deltas > 0) or np.all(0 > all_deltas))
    if same_sign and all(v >= 0.002 for v in means.values()):
        return VERDICT_SUFFICIENT
    if all(0.001 > abs(v) for v in means.values()) or not same_sign:
        return VERDICT_USELESS
    return VERDICT_MORE


def verdicts_for(results):
    verdicts = {}
    models = sorted({m for fam in FAMILIES if fam != "L0" for m in results.get(fam, {})})
    for family, flag in FAMILIES.items():
        if family == "L0" or family not in results:
            continue
        deltas = {m: family_deltas(results, family, m) for m in models if m in results[family]}
        verdicts[family] = (classify(deltas), deltas, flag)
    return verdicts


def _fmt_delta(deltas):
    mean = float(np.mean(deltas))
    se = float(np.std(deltas, ddof=1) / np.sqrt(len(deltas))) if len(deltas) > 1 else 0.0
    per_fold = " ".join(f"{v:+.4f}" for v in deltas)
    return mean, se, per_fold


def write_report(results):
    verdicts = verdicts_for(results)
    models = sorted({m for fam in verdicts for m in results.get(fam, {})})
    lines = [
        "# Feature research: эффект семейств L1–L11 на прогноз задержки",
        "",
        "Протокол: add-one к L0, expanding folds `validation.*`, primary PR-AUC",
        f"по фолдам; фолды: {results.get('protocol', {}).get('folds', 'см. results.json')}.",
        "Δ = mean PR-AUC варианта − mean PR-AUC L0; se — по per-fold Δ.",
        "Правило вердикта: «достаточно оснований» — Δmean ≥ +0.002 в обеих моделях",
        "и знак per-fold Δ одинаков во всех фолдах обеих моделей; «бесполезно» —",
        "|Δmean| меньше 0.001 в обеих моделях или знак per-fold Δ разнонаправлен;",
        "иначе «нужны доп. исследования». Фолдов меньше 3 — автоматически последнее.",
        "",
        "| Семейство | Флаг | Модель | PR-AUC L0 | Δmean±se | Δ per-fold "
        "| ROC-AUC L0 | ΔROC | Вердикт |",
        "|---|---|---|---:|---:|---|---:|---:|---|",
    ]
    for family, _flag in FAMILIES.items():
        if family == "L0" or family not in verdicts:
            continue
        verdict, deltas, flag = verdicts[family]
        for model in models:
            if model not in deltas:
                continue
            d_pr = deltas[model]
            mean_pr, se_pr, per_fold = _fmt_delta(d_pr)
            base_roc = results["L0"][model]["roc_auc_mean"]
            var_roc = results[family][model]["roc_auc_mean"]
            lines.append(
                f"| {family} | `{flag}` | {model} | {results['L0'][model]['pr_auc_mean']:.4f} "
                f"| {mean_pr:+.4f}±{se_pr:.4f} | {per_fold} | {base_roc:.4f} "
                f"| {var_roc - base_roc:+.4f} | {verdict} |"
            )
    n_checked = len(verdicts)
    lines += [
        "",
        "## Покрытие",
        "",
        f"Проверено кандидатных листьев: {n_checked}/11 (L1–L11). "
        "Всего листьев дерева: 12; X1 (погода) не проверен — нет источника данных; "
        "X2 (праздники) закрыт семейством L11 (правило-вычислимые). "
        f"Итого покрытие {n_checked}/12.",
        "",
        "## Вердикты",
        "",
    ]
    for family, (verdict, _d, flag) in verdicts.items():
        lines.append(f"- {family} (`{flag}`): {verdict}")
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n")

    tree_path = OUT_DIR / "coverage_tree.md"
    if tree_path.exists():
        text = tree_path.read_text()
        for family, (verdict, _d, _f) in verdicts.items():
            node = family.split("_")[0]
            rows = []
            for row in text.splitlines():
                if row.startswith(f"| {node} |") and "не проверено" in row:
                    row = row.replace("не проверено", verdict)
                rows.append(row)
            text = "\n".join(rows) + "\n"
        tree_path.write_text(text)
    print(f"сохранено: {OUT_DIR / 'report.md'}; вердикты проставлены в coverage_tree.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "lgbm", "both"], default="both")
    parser.add_argument("--families", default="",
                        help="список через запятую, напр. L0,L1_short; пусто = все")
    parser.add_argument("--no-include-lags", action="store_true",
                        help="контроль: матрица без базовых лаг L0")
    parser.add_argument("--smoke-rows", type=int, default=None,
                        help="только для проверки харнесса: первые N строк, results_smoke.json")
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--force-rebuild", action="store_true",
                        help="игнорировать parquet-кэш семейств")
    parser.add_argument("--report", action="store_true",
                        help="перегенерировать report.md из results.json")
    args = parser.parse_args()

    if args.report:
        write_report(json.loads((OUT_DIR / "results.json").read_text()))
        return
    models = ["logreg", "lgbm"] if args.model == "both" else [args.model]
    families = (
        [f.strip() for f in args.families.split(",") if f.strip()]
        if args.families else list(FAMILIES)
    )
    run_matrix(models, families, include_lags=not args.no_include_lags,
               smoke_rows=args.smoke_rows, max_folds=args.max_folds,
               force_rebuild=args.force_rebuild)


if __name__ == "__main__":
    main()