"""Выбор порога классификации по политикам и оценка ошибок.

Бизнес-асимметрия (задача: предупреждать задержки >15 мин): пропуск
задержки (FN: сказали «задержки нет», а она есть) дороже ложной тревоги
(FP: предупредили, задержки не случилось). Политика cost выбирает порог
минимизацией цены FP + fn_cost_ratio*FN (fn_cost_ratio = цена FN в
единицах цены FP) на истории.

Сетка порогов та же, что была в train.py (0.05–0.95, 181 точка).
Политики f1/f05/prec50/fixed05 оставлены для сопоставимости с прежним
прогоном metric_research (когда считали FP дороже FN): f05 и prec50
завышают порог и при новой асимметрии не подходят как дефолт — см.
EXPERIMENT_PLAN.md.
"""

import numpy as np

THRESHOLDS = np.linspace(0.05, 0.95, 181)
POLICIES = ("f1", "f2", "cost", "rec80", "fixed05", "f05", "prec50")


def _counts_at_thresholds(proba, y, thresholds=THRESHOLDS):
    """(TP, FP, FN) для каждой сетки порогов: предсказано позитивом — proba не ниже t."""
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y, dtype=int)
    order = np.argsort(proba, kind="mergesort")
    sorted_proba = proba[order]
    sorted_y = y[order]
    total_pos = int(y.sum())
    cum_pos = np.concatenate([[0], np.cumsum(sorted_y)])
    start = np.searchsorted(sorted_proba, thresholds, side="left")
    pred_pos = len(y) - start
    tp = total_pos - cum_pos[start]
    fp = pred_pos - tp
    fn = total_pos - tp
    return tp.astype(float), fp.astype(float), fn.astype(float)


def _fbeta(tp, fp, fn, beta):
    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / np.maximum(tp + fn, 1.0)
    b2 = beta * beta
    denom = b2 * precision + recall
    return np.where(denom > 0, (1.0 + b2) * precision * recall / np.maximum(denom, 1e-12), 0.0)


def select_threshold(proba, y, policy="f2", fn_cost_ratio=2.0):
    """Порог по политике на истории (proba, y).

    'cost' — минимум FP + fn_cost_ratio*FN (FN дороже FP).
    'rec80' — максимум precision при recall не ниже 0.8.
    """
    if policy == "fixed05":
        return 0.5
    tp, fp, fn = _counts_at_thresholds(proba, y)
    if policy == "f1":
        scores = _fbeta(tp, fp, fn, beta=1.0)
        return float(THRESHOLDS[int(np.argmax(scores))])
    if policy == "f05":
        scores = _fbeta(tp, fp, fn, beta=0.5)
        return float(THRESHOLDS[int(np.argmax(scores))])
    if policy == "f2":
        scores = _fbeta(tp, fp, fn, beta=2.0)
        return float(THRESHOLDS[int(np.argmax(scores))])
    if policy == "cost":
        costs = fp + fn_cost_ratio * fn
        return float(THRESHOLDS[int(np.argmin(costs))])
    if policy == "prec50":
        precision = tp / np.maximum(tp + fp, 1.0)
        recall = tp / np.maximum(tp + fn, 1.0)
        ok = precision >= 0.5
        if not np.any(ok):
            return float(THRESHOLDS[int(np.argmax(precision))])
        masked = np.where(ok, recall, -1.0)
        return float(THRESHOLDS[int(np.argmax(masked))])
    if policy == "rec80":
        precision = tp / np.maximum(tp + fp, 1.0)
        recall = tp / np.maximum(tp + fn, 1.0)
        ok = recall >= 0.8
        if not np.any(ok):
            # даже на самом низком пороге recall < 0.8 — берём максимум recall
            return float(THRESHOLDS[int(np.argmax(recall))])
        masked = np.where(ok, precision, -1.0)
        return float(THRESHOLDS[int(np.argmax(masked))])
    raise ValueError(f"Неизвестная политика порога: {policy!r}")


def confusion_at(proba, y, threshold):
    """(tp, fp, fn, tn) при предсказании позитива для proba не ниже threshold."""
    pred = np.asarray(proba, dtype=float) >= threshold
    y = np.asarray(y, dtype=int)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum((~pred) & (y == 1)))
    tn = int(np.sum((~pred) & (y == 0)))
    return tp, fp, fn, tn


def error_cost(tp, fp, fn, n, fn_cost_ratio):
    """Стоимость ошибок на 1000 рейсов при цене FN = fn_cost_ratio * цены FP."""
    if n == 0:
        return 0.0
    return (fp + fn_cost_ratio * fn) * 1000.0 / n


def fbeta_score(tp, fp, fn, beta):
    """F-бета по матрице ошибок; beta=2 штрафует пропуск (FN) сильнее ложной тревоги."""
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    b2 = beta * beta
    return (1.0 + b2) * precision * recall / max(b2 * precision + recall, 1e-12)


def fbeta_at(proba, y, threshold, beta=2.0):
    """F-бета при фиксированном пороге."""
    tp, fp, fn, _ = confusion_at(proba, y, threshold)
    return fbeta_score(tp, fp, fn, beta)


def policy_report(proba, y, threshold, fn_cost_ratios=(1.0, 2.0, 5.0, 10.0)):
    """Метрики при фиксированном пороге: precision/recall/F1/F2 и стоимость по r.

    cost_per_1000[r] = (FP + r*FN)*1000/n — цена пропущенной задержки
    в r единицах цены ложной тревоги.
    """
    y = np.asarray(y, dtype=int)
    tp, fp, fn, tn = confusion_at(proba, y, threshold)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "threshold": round(float(threshold), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "f2": round(fbeta_score(tp, fp, fn, beta=2.0), 4),
        "cost_per_1000": {
            str(ratio): round(error_cost(tp, fp, fn, len(y), ratio), 3)
            for ratio in fn_cost_ratios
        },
    }
