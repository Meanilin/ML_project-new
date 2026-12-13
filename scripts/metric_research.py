"""Харнесс исследования политик порога (FN дороже FP): аналогично feature_research.

OOF-прогнозы L0 (logreg, lgbm) генерируются теми же expanding-фолдами и
make_estimator из scripts/train.py и кэшируются в parquet. Оценка политик —
вложенная: порог на фолде k выбирается только по OOF-фолдам раньше k,
применяется к фолду k. M0_f1 — та же вложенная схема для старого правила
train.py (F1), без подгонки порога на оцениваемом фолде.

Асимметрия (см. my_research.metrics): пропуск задержки (FN) дороже ложной
тревоги (FP); стоимость — (FP + r*FN) на 1000 рейсов, r = цена FN в
единицах цены FP. M7_f05_legacy — политика прежнего прогона (тогда считали
FP дороже FN) — оставлена, чтобы показать цену старого дефолта.

Запуск:
    uv run scripts/metric_research.py --model lgbm
    uv run scripts/metric_research.py --model logreg
    uv run scripts/metric_research.py --report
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
from sklearn.metrics import average_precision_score, roc_auc_score

from my_research.data.flights import prepare_flights
from my_research.features.build import (
    CATEGORICAL_FEATURES,
    HIGH_CARDINALITY_FEATURES,
)
from my_research.metrics import policy_report, select_threshold

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "metric_research"
CACHE_DIR = OUT_DIR / "cache"
RAW_FILE = ROOT / "data" / "raw" / "flights_sample_3m.csv"
L0_CACHE = ROOT / "outputs" / "feature_research" / "cache" / "L0.parquet"
CAT_COLS = set(CATEGORICAL_FEATURES + HIGH_CARDINALITY_FEATURES)
EVAL_LAMBDAS = (1.0, 2.0, 5.0, 10.0)
PRIMARY_LAMBDAS = (2.0, 5.0)

POLICY_DEFS = {
    "M0_f1": ("f1", {}),
    "M1_f2": ("f2", {}),
    "M2_cost_fn2": ("cost", {"fn_cost_ratio": 2.0}),
    "M3_cost_fn5": ("cost", {"fn_cost_ratio": 5.0}),
    "M4_cost_fn10": ("cost", {"fn_cost_ratio": 10.0}),
    "M5_rec80": ("rec80", {}),
    "M6_fixed05": ("fixed05", {}),
    "M7_f05_legacy": ("f05", {}),
}
VERDICT_SUFFICIENT = "достаточно оснований"
VERDICT_USELESS = "бесполезно"
VERDICT_MORE = "нужны доп. исследования"


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_metric", ROOT / "scripts" / "train.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


train_mod = _load_train_module()
expanding_folds = train_mod.expanding_folds
make_estimator = train_mod.make_estimator


def compose_cfg(model):
    config_dir = str(ROOT / "configs")
    with initialize_config_dir(config_dir=config_dir, version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"model={model}"])
    for flag in (
        "include_short_lags", "include_long_lags", "include_route_lags",
        "include_seasonal_lags", "include_dest_congestion",
        "include_relations", "include_calendar", "include_oof_encoding",
    ):
        cfg.features[flag] = False
    cfg.features.include_lags = True
    return cfg


def oof_path(model):
    return CACHE_DIR / f"oof_{model}.parquet"


def ensure_oof(model, force_rebuild):
    path = oof_path(model)
    if path.exists() and not force_rebuild:
        return pd.read_parquet(path)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfg = compose_cfg(model)
    flown = prepare_flights(RAW_FILE, 15.0)
    X = pd.read_parquet(L0_CACHE)
    assert len(X) == len(flown), "L0 cache не aligned с flown"
    y = flown["delayed"].to_numpy()
    dates_all = flown["FL_DATE"].to_numpy()
    test = (flown["FL_DATE"] >= cfg.data.test_split_date).to_numpy()
    dates_tr = dates_all[~test]
    folds = expanding_folds(dates_tr, cfg)
    is_raw = model == "lgbm"
    cat_features = None
    if is_raw:
        for c in CAT_COLS & set(X.columns):
            X[c] = X[c].astype("category")
        cat_features = sorted(CAT_COLS & set(X.columns))
    frames = []
    for i, (v_start, v_end) in enumerate(folds, 1):
        t0 = time.time()
        tr = np.datetime64(v_start) > dates_all
        va = (dates_all >= np.datetime64(v_start)) & (np.datetime64(v_end) > dates_all)
        est = make_estimator(cfg, None, cat_features=cat_features)
        est.fit(X[tr], y[tr])
        proba = est.predict_proba(X[va])[:, 1]
        frames.append(pd.DataFrame({
            "proba": proba,
            "y": y[va].astype(int),
            "FL_DATE": pd.to_datetime(dates_all[va]),
            "fold": i,
        }))
        print(f"[{model}] OOF fold {i}: n={int(va.sum())} ({time.time() - t0:.0f}с)", flush=True)
    oof = pd.concat(frames, ignore_index=True)
    assert len(oof) > 0
    oof.to_parquet(path)
    print(f"cache: {path} {oof.shape}", flush=True)
    return oof


def evaluate_model(model, oof):
    fold_ids = sorted(oof["fold"].unique().tolist())
    per_fold_free = {}
    for fid in fold_ids:
        part = oof[oof["fold"] == fid]
        per_fold_free[fid] = {
            "roc_auc": round(float(roc_auc_score(part["y"], part["proba"])), 4),
            "pr_auc": round(float(average_precision_score(part["y"], part["proba"])), 4),
            "pauc_fpr10": round(float(roc_auc_score(part["y"], part["proba"], max_fpr=0.1)), 4),
        }
    by_policy = {}
    for name, (policy, kwargs) in POLICY_DEFS.items():
        rows = []
        for fid in fold_ids:
            if 2 > fid:
                continue
            history = oof[fid > oof["fold"]]
            current = oof[oof["fold"] == fid]
            threshold = select_threshold(
                history["proba"].to_numpy(), history["y"].to_numpy(), policy, **kwargs
            )
            rep = policy_report(
                current["proba"].to_numpy(), current["y"].to_numpy(),
                threshold, EVAL_LAMBDAS,
            )
            rep = {"fold": int(fid), **rep}
            rows.append(rep)
        by_policy[name] = rows
    pooled_t = select_threshold(oof["proba"].to_numpy(), oof["y"].to_numpy(), "f1")
    return {
        "threshold_free": per_fold_free,
        "policies": by_policy,
        "pooled_oof_f1_threshold_reference": round(float(pooled_t), 4),
        "n_oof": int(len(oof)),
    }


def _mean_cost(rows, lam):
    return float(np.mean([r["cost_per_1000"][str(lam)] for r in rows]))


def classify_policies(results):
    """Вердикт шага 5: политика vs M0_f1 по стоимости при lambda=2 и lambda=5."""
    verdicts = {}
    models = [m for m in ("logreg", "lgbm") if m in results]
    for name in POLICY_DEFS:
        if name == "M0_f1":
            continue
        reduction = {}
        worse = 0
        total = 0
        for model in models:
            base = results[model]["policies"]["M0_f1"]
            rows = results[model]["policies"][name]
            for lam in PRIMARY_LAMBDAS:
                base_mean = _mean_cost(base, lam)
                pol_mean = _mean_cost(rows, lam)
                reduction[(model, lam)] = (
                    (base_mean - pol_mean) / base_mean if base_mean > 0 else 0.0
                )
                for b_row, p_row in zip(base, rows, strict=True):
                    total += 1
                    if p_row["cost_per_1000"][str(lam)] > b_row["cost_per_1000"][str(lam)]:
                        worse += 1
        all_big = all(v >= 0.05 for v in reduction.values())
        all_small = all(0.01 > v for v in reduction.values())
        never_worse = worse == 0
        majority_worse = total > 0 and worse * 2 > total
        if all_big and never_worse:
            verdict = VERDICT_SUFFICIENT
        elif all_small or majority_worse:
            verdict = VERDICT_USELESS
        else:
            verdict = VERDICT_MORE
        verdicts[name] = {
            "verdict": verdict,
            "cost_reduction": {
                f"{m}/lambda={lam}": round(v, 4) for (m, lam), v in reduction.items()
            },
            "folds_worse": worse,
            "comparisons": total,
        }
    return verdicts


def write_report(results):
    verdicts = classify_policies(results)
    lines = [
        "# Metric research: политики порога при цене FN дороже FP",
        "",
        "Протокол: OOF тех же 6 expanding-фолдов (logreg, lgbm, L0); порог политики",
        "на фолде k выбирается по OOF-фолдам раньше k, оценивается на фолде k;",
        "в оценку входят фолды 2–6. Стоимость — ошибок на 1000 рейсов:",
        "cost_per_1000[r] = (FP + r*FN)*1000/n, r = цена FN / цена FP. M0_f1 —",
        "вложенный аналог старого правила train.py; M7_f05_legacy — дефолт",
        "предыдущего прогона (тогда считали FP дороже FN).",
        "Правило вердикта: см. coverage_tree.md (снижение cost не меньше 5% при",
        "r=2 и r=5 в обеих моделях и ни одного фолда хуже — «достаточно»).",
        "",
        "| Политика | Модель | Порог mean | Precision | Recall | Cost r=1 "
        "| Cost r=2 | Cost r=5 | Cost r=10 | Вердикт |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name in POLICY_DEFS:
        for model in ("logreg", "lgbm"):
            if model not in results:
                continue
            rows = results[model]["policies"][name]
            if not rows:
                continue
            verdict = "база" if name == "M0_f1" else verdicts[name]["verdict"]
            lines.append(
                f"| {name} | {model} "
                f"| {np.mean([r['threshold'] for r in rows]):.3f} "
                f"| {np.mean([r['precision'] for r in rows]):.3f} "
                f"| {np.mean([r['recall'] for r in rows]):.3f} "
                f"| {_mean_cost(rows, 1.0):.1f} | {_mean_cost(rows, 2.0):.1f} "
                f"| {_mean_cost(rows, 5.0):.1f} | {_mean_cost(rows, 10.0):.1f} | {verdict} |"
            )
    lines += ["", "## Порог-независимые метрики по фолдам (OOF)", ""]
    for model in ("logreg", "lgbm"):
        if model not in results:
            continue
        tf = results[model]["threshold_free"]
        roc = " ".join(f"{tf[str(k)]['roc_auc']:.4f}" for k in sorted(tf, key=int))
        pr = " ".join(f"{tf[str(k)]['pr_auc']:.4f}" for k in sorted(tf, key=int))
        pauc = " ".join(f"{tf[str(k)]['pauc_fpr10']:.4f}" for k in sorted(tf, key=int))
        lines.append(f"- {model}: ROC-AUC [{roc}]; PR-AUC [{pr}]; pAUC@FPR10% [{pauc}]")
    lines += ["", "## Вердикты политик", ""]
    for name, info in verdicts.items():
        lines.append(f"- {name}: {info['verdict']} (снижение cost: {info['cost_reduction']})")
    lines += [
        "",
        "## Внедрение",
        "",
        "Асимметрия стоимости перевёрнута относительно предыдущего прогона:",
        "теперь FN (пропущенная задержка) дороже FP (ложная тревога), поэтому",
        "кандидаты — recall-ориентированные политики f2/rec80/cost_fn*, а прежний",
        "дефолт f05 (M7_f05_legacy) здесь только как антипример. Дефолт train.py —",
        "threshold.policy в конфиге; до нового прогона выставлен f2, финальный выбор",
        "делается по вердиктам этой матрицы (при равном cost — политика с большим recall).",
        "Денежное r не задано — его задаёт конфиг при появлении цены.",
        "",
        "## Покрытие",
        "",
        "Проверено политик: 7/7 кандидатов (M1–M6 + M7_legacy) против базы M0.",
        "Всего листьев 9; X1 (денежное r), X2 (сегментные пороги), X3 (лимит алертов)",
        "не проверены. Итого 7/9.",
        "",
    ]
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n")
    tree_path = OUT_DIR / "coverage_tree.md"
    if tree_path.exists():
        text = tree_path.read_text()
        for name, info in verdicts.items():
            node = name.split("_")[0]
            rows = []
            for row in text.splitlines():
                if row.startswith(f"| {node} |") and "не проверено" in row:
                    row = row.replace("не проверено", info["verdict"])
                rows.append(row)
            text = "\n".join(rows) + "\n"
        tree_path.write_text(text)
    print(f"сохранено: {OUT_DIR / 'report.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "lgbm", "both"], default="both")
    parser.add_argument("--force-rebuild-oof", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    results_path = OUT_DIR / "results.json"
    if args.report:
        write_report(json.loads(results_path.read_text()))
        return
    models = ["logreg", "lgbm"] if args.model == "both" else [args.model]
    results = {}
    if results_path.exists():
        results = json.loads(results_path.read_text())
    results.setdefault("protocol", {
        "eval_lambdas": list(EVAL_LAMBDAS),
        "primary_lambdas": list(PRIMARY_LAMBDAS),
        "policies": list(POLICY_DEFS),
        "nested": "threshold по OOF-фолдам раньше оцениваемого, фолды 2-6",
    })
    for model in models:
        print(f"[{model}] OOF…", flush=True)
        oof = ensure_oof(model, args.force_rebuild_oof)
        results[model] = evaluate_model(model, oof)
        print(
            f"[{model}] pooled F1 threshold (reference): "
            f"{results[model]['pooled_oof_f1_threshold_reference']}",
            flush=True,
        )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"сохранено: {results_path}")


if __name__ == "__main__":
    main()
