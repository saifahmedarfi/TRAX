"""Phase-2 statistics (research_design.md §5–§6): bootstrap tests, Holm, residualisation,
recovery-ratio CI."""

from __future__ import annotations

import numpy as np

from .metrics import auroc


def _strat(rng, y):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def auroc_test(y, s, n_boot: int = 2000, seed: int = 0) -> dict:
    """AUROC, 95% stratified-bootstrap CI and one-sided p-value for AUROC > 0.5
    (share of resamples at or below 0.5)."""
    y, s = np.asarray(y), np.asarray(s)
    if len(np.unique(y)) < 2:
        return {"auroc": float("nan"), "ci95": [float("nan")] * 2, "p_gt_half": float("nan"), "n": int(len(y)), "pos": int(y.sum())}
    rng = np.random.default_rng(seed)
    b = np.array([auroc(y[i], s[i]) for i in (_strat(rng, y) for _ in range(n_boot))])
    return {"auroc": auroc(y, s), "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
            "p_gt_half": float((1 + np.sum(b <= 0.5)) / (1 + n_boot)), "n": int(len(y)), "pos": int(y.sum())}


def paired_auroc_diff(y, s1, s2, n_boot: int = 2000, seed: int = 0) -> dict:
    """AUROC(s1) - AUROC(s2) on the same items; paired stratified bootstrap; two-sided p."""
    y, s1, s2 = np.asarray(y), np.asarray(s1), np.asarray(s2)
    ok = np.isfinite(s1) & np.isfinite(s2)
    y, s1, s2 = y[ok], s1[ok], s2[ok]
    if len(np.unique(y)) < 2:
        return {"diff": float("nan"), "ci95": [float("nan")] * 2, "p_two_sided": float("nan"), "n": int(len(y))}
    rng = np.random.default_rng(seed)
    d = np.array([auroc(y[i], s1[i]) - auroc(y[i], s2[i]) for i in (_strat(rng, y) for _ in range(n_boot))])
    est = auroc(y, s1) - auroc(y, s2)
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return {"diff": float(est), "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "p_two_sided": float(min(1.0, p)), "n": int(len(y))}


def holm(pvals: dict) -> dict:
    """Holm–Bonferroni adjusted p-values (step-down, monotone)."""
    keys = [k for k, p in pvals.items() if p is not None and np.isfinite(p)]
    order = sorted(keys, key=lambda k: pvals[k])
    m, running, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def residualise(src_score, src_cov, tgt_score, tgt_cov, min_sd: float = 0.01, return_kept: bool = False):
    """Remove the part of the monitor score linearly predictable from covariates. OLS (with
    intercept) is fitted on the source eval set only and applied unchanged to the target.
    Covariates with SD < `min_sd` in the source are dropped: their coefficient is not
    identified there (e.g. script ratio is ~1.0 in English) and would turn target-language
    variation into noise (research_design.md deviations log, 2026-12-08)."""
    src_cov, tgt_cov = np.asarray(src_cov, float), np.asarray(tgt_cov, float)
    keep = src_cov.std(0) >= min_sd
    src_cov, tgt_cov = src_cov[:, keep], tgt_cov[:, keep]
    A = np.column_stack([np.ones(len(src_cov)), src_cov])
    beta, *_ = np.linalg.lstsq(A, np.asarray(src_score, float), rcond=None)
    pred = lambda cov, s: np.asarray(s, float) - np.column_stack([np.ones(len(cov)), cov]) @ beta
    out = (pred(src_cov, src_score), pred(tgt_cov, tgt_score))
    return (*out, keep) if return_kept else out


def recovery_ci(y, s_transfer, s_ceiling, n_boot: int = 2000, seed: int = 0, min_ceiling_lo: float = 0.55) -> dict:
    """Recovery ratio (AUROC_transfer - .5) / (AUROC_ceiling - .5) with a paired bootstrap CI.
    Undefined when the ceiling's CI lower bound is <= `min_ceiling_lo` (§5 rule)."""
    y, a, c = np.asarray(y), np.asarray(s_transfer), np.asarray(s_ceiling)
    rng = np.random.default_rng(seed)
    rat, ceil = [], []
    for _ in range(n_boot):
        i = _strat(rng, y)
        at, ac = auroc(y[i], a[i]), auroc(y[i], c[i])
        ceil.append(ac)
        rat.append((at - 0.5) / (ac - 0.5) if ac > 0.5 else np.nan)
    c_lo = float(np.quantile(ceil, 0.025))
    at, ac = auroc(y, a), auroc(y, c)
    defined = c_lo > min_ceiling_lo
    return {"ratio": float((at - 0.5) / (ac - 0.5)) if ac > 0.5 else float("nan"),
            "ci95": [float(np.nanquantile(rat, 0.025)), float(np.nanquantile(rat, 0.975))] if defined else None,
            "ceiling_ci_lo": c_lo, "defined": bool(defined)}
