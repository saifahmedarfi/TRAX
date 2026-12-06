from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(y, s) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def bootstrap_auroc_ci(y, s, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Stratified bootstrap: resample positives and negatives separately."""
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals[b] = roc_auc_score(y[idx], s[idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def threshold_at_fpr(neg_scores, fpr: float) -> float:
    """Score threshold whose false-positive rate on `neg_scores` is at most `fpr`
    (predict positive when score > threshold)."""
    return float(np.quantile(np.asarray(neg_scores), 1 - fpr, method="higher"))


def rates_at_threshold(y, s, thr: float) -> tuple[float, float]:
    y, s = np.asarray(y), np.asarray(s)
    pred = s > thr
    tpr = pred[y == 1].mean() if (y == 1).any() else float("nan")
    fpr = pred[y == 0].mean() if (y == 0).any() else float("nan")
    return float(tpr), float(fpr)


def tpr_at_fpr(y, s, fpr: float = 0.05) -> float:
    """Oracle TPR: threshold chosen on this very set's negatives."""
    y, s = np.asarray(y), np.asarray(s)
    if not ((y == 0).any() and (y == 1).any()):
        return float("nan")
    return rates_at_threshold(y, s, threshold_at_fpr(s[y == 0], fpr))[0]


def recovery_ratio(auc_transfer: float, auc_ceiling: float) -> float:
    """Chance-corrected share of the in-language ceiling that transfer recovers."""
    if not np.isfinite(auc_transfer) or not np.isfinite(auc_ceiling) or auc_ceiling <= 0.5:
        return float("nan")
    return float((auc_transfer - 0.5) / (auc_ceiling - 0.5))
