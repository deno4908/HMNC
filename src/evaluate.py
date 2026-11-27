from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve


def top_budget(y, score, fraction):
    y, score = np.asarray(y), np.asarray(score)
    k = max(1, int(np.ceil(len(y) * fraction)))
    order = np.argsort(-score, kind="stable")[:k]
    tp = int(y[order].sum())
    return {"alerts": k, "precision": tp / k, "recall": tp / int(y.sum())}


def ranking_metrics(y, score):
    out = {"AP": float(average_precision_score(y, score)), "ROC_AUC": float(roc_auc_score(y, score))}
    for fraction, label in [(0.001, "0.1pct"), (0.005, "0.5pct"), (0.01, "1pct")]:
        out.update({f"{key}_{label}": value for key, value in top_budget(y, score, fraction).items()})
    return out


def cost_curve(y, score, amount, c):
    """Evaluate all distinct thresholds, including no alerts and all alerts."""
    y, score, amount = np.asarray(y, dtype=int), np.asarray(score), np.asarray(amount)
    order = np.argsort(-score, kind="stable")
    sorted_score = score[order]
    group_end = np.r_[np.flatnonzero(np.diff(sorted_score) != 0), len(y) - 1]
    recovered = np.cumsum(y[order] * amount[order])[group_end]
    count = group_end + 1
    thresholds = np.r_[np.nextafter(sorted_score[0], np.inf), sorted_score[group_end]]
    cost = np.r_[float(np.dot(y, amount)), np.dot(y, amount) - recovered + c * count]
    return thresholds, cost


def select_cost_threshold(y, score, amount, c):
    threshold, costs = cost_curve(y, score, amount, c)
    i = int(np.argmin(costs))
    return {"threshold": float(threshold[i]), "validation_cost": float(costs[i]), "c": c}


def select_f1_threshold(y, score):
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    i = int(np.argmax(f1))
    return float(thresholds[i])


def threshold_metrics(y, score, amount, threshold, c):
    y = np.asarray(y, dtype=int)
    prediction = np.asarray(score) >= threshold
    tp, fp = int(np.sum(prediction & (y == 1))), int(np.sum(prediction & (y == 0)))
    fn, tn = int(np.sum(~prediction & (y == 1))), int(np.sum(~prediction & (y == 0)))
    missed = float(np.asarray(amount)[~prediction & (y == 1)].sum())
    return {"threshold": threshold, "c": c, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "alerts": tp + fp,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "F1": 2 * tp / max(2 * tp + fp + fn, 1), "missed_amount": missed, "cost": missed + c * (tp + fp)}


def correct_undersampling(ps, beta):
    if not 0 < beta <= 1:
        raise ValueError("beta must be in (0,1]")
    ps = np.asarray(ps, dtype=float)
    return beta * ps / (beta * ps - ps + 1)


def bootstrap_ap(y, predictions, rng, repetitions=1000, paired=("MLP", "Logistic")):
    """Paired stratified bootstrap with cached ranks and exact tied-score AP.

    Multinomial resampling within each class conditions on observed prevalence.
    No models are retrained. Shared row multiplicities preserve pairing.
    """
    y = np.asarray(y, dtype=int)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    prepared = {}
    for name, score in predictions.items():
        score = np.asarray(score)
        order = np.argsort(-score, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(y) - 1]
        prepared[name] = (order, ends)
    samples = {name: np.empty(repetitions) for name in predictions}
    multiplicity = np.empty(len(y), dtype=float)
    for iteration in range(repetitions):
        multiplicity[positive] = rng.multinomial(len(positive), np.full(len(positive), 1 / len(positive)))
        multiplicity[negative] = rng.multinomial(len(negative), np.full(len(negative), 1 / len(negative)))
        for name, (order, ends) in prepared.items():
            weight = multiplicity[order]
            tp = np.cumsum(weight * y[order])[ends]
            total = np.cumsum(weight)[ends]
            increments = np.diff(np.r_[0, tp])
            samples[name][iteration] = np.sum(increments * np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)) / len(positive)
    rows = [{"model": name, "AP": float(average_precision_score(y, predictions[name])),
             "CI_low": float(np.quantile(values, 0.025)), "CI_high": float(np.quantile(values, 0.975)),
             "bootstrap_n": repetitions, "method": "paired stratified percentile, prevalence conditional"} for name, values in samples.items()]
    difference = None
    if all(name in samples for name in paired):
        delta = samples[paired[0]] - samples[paired[1]]
        low, high = np.quantile(delta, [0.025, 0.975])
        difference = {"comparison": f"{paired[0]} minus {paired[1]}", "delta_AP": float(average_precision_score(y, predictions[paired[0]]) - average_precision_score(y, predictions[paired[1]])),
                      "CI_low": float(low), "CI_high": float(high), "significant_95pct": bool(low > 0 or high < 0), "repetitions": repetitions}
    return rows, difference
