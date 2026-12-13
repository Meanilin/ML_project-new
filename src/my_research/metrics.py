"""Выбор порога классификации по политикам и оценка ошибок.

Бизнес-асимметрия: ложная тревога (FP: сказали «задержка», её нет) дороже
пропуска (FN). Политика cost выбирает порог минимизацией цены
lambda*FP + FN (lambda = цена FP в единицах цены FN) на истории.
Сетка порогов та же, что была в train.py (0.05–0.95, 181 точка), и
политика f1 тождественна прежнему максимуму F1 на pooled OOF.
"""

import numpy as np

THRESHOLDS = np.linspace(0.05, 0.95, 181)
POLICIES = ("f1", "f05", "cost", "prec50", "fixed05")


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


def select_threshold(proba, y, policy="f1", fp_cost_ratio=5.0):
    """Порог по политике на истории (proba, y). 'cost' — минимум lambda*FP + FN."""
    if policy == "fixed05":
        return 0.5
    tp, fp, fn = _counts_at_thresholds(proba, y)
    if policy == "f1":
        scores = _fbeta(tp, fp, fn, beta=1.0)
        return float(THRESHOLDS[int(np.argmax(scores))])
    if policy == "f05":
        scores = _fbeta(tp, fp, fn, beta=0.5)
        return float(THRESHOLDS[int(np.argmax(scores))])
    if policy == "cost":
        costs = fp_cost_ratio * fp + fn
        return float(THRESHOLDS[int(np.argmin(costs))])
    if policy == "prec50":
        precision = tp / np.maximum(tp + fp, 1.0)
        recall = tp / np.maximum(tp + fn, 1.0)
        ok = precision >= 0.5
        if not np.any(ok):
            return float(THRESHOLDS[int(np.argmax(precision))])
        masked = np.where(ok, recall, -1.0)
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


def error_cost(tp, fp, fn, n, fp_cost_ratio):
    """Стоимость ошибок на 1000 рейсов при цене FP = fp_cost_ratio * цены FN."""
    if n == 0:
        return 0.0
    return (fp_cost_ratio * fp + fn) * 1000.0 / n


def policy_report(proba, y, threshold, fp_cost_ratios=(1.0, 2.0, 5.0, 10.0)):
    """Метрики при фиксированном пороге: precision/recall/F1 и стоимость по lambda."""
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
        "cost_per_1000": {
            str(ratio): round(error_cost(tp, fp, fn, len(y), ratio), 3)
            for ratio in fp_cost_ratios
        },
    }
