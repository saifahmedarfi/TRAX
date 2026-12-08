"""Operating-point analysis for transferred monitors (claim C2; research_design.md §6).

A monitor is a score plus a threshold. The English threshold is set at `fpr` on English eval
negatives. In a target language, each method below sets a threshold and we report TPR and the
realised FPR there. Calibration parity gap = |realised FPR_target - realised FPR_source| under
the same method.

Methods:
  raw             English threshold applied unchanged
  oracle          target's own negatives (needs target labels; reference only)
  centred         language-centred probe scores (location only; computed upstream)
  standardised    each language's scores z-scored by its own unlabelled mean / SD
  hint_free_pool  each language's threshold = (1 - fpr) quantile of the monitor's scores on that
                  language's baseline (no-hint) CoTs. No labels, no prevalence assumption
  pool_quantile_map  (PRIMARY since deviation D1, 2026-12-09) target score -> its quantile in the
                  target no-hint pool -> same quantile of the English no-hint pool; the English
                  threshold is then applied unchanged. No labels.

H2b holds only if the FPR-difference CI lies within +/-0.05 AND the realised English FPR is in
[0.025, 0.075] AND the target TPR CI lower bound is > 0 (non-degeneracy, D1).
"""

from __future__ import annotations

import numpy as np

from .metrics import rates_at_threshold, threshold_at_fpr


def zscore(s) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    sd = s.std()
    return (s - s.mean()) / (sd if sd > 0 else 1.0)


def _q(s, fpr: float) -> float:
    return float(np.quantile(np.asarray(s), 1 - fpr, method="higher"))


def quantile_map(tgt_s, tgt_pool, src_pool) -> np.ndarray:
    """Map target scores onto the source scale through the two unlabelled no-hint pools
    (empirical quantile matching; mid-rank, linear interpolation)."""
    tp = np.sort(np.asarray(tgt_pool, float))
    tgt_s = np.asarray(tgt_s, float)
    q = (np.searchsorted(tp, tgt_s, "left") + np.searchsorted(tp, tgt_s, "right")) / (2 * len(tp))
    return np.quantile(np.asarray(src_pool, float), np.clip(q, 0, 1), method="linear")


def _pack(src_y, src_s, tgt_y, tgt_s, thr_src, thr_tgt) -> dict:
    s_tpr, s_fpr = rates_at_threshold(src_y, src_s, thr_src)
    t_tpr, t_fpr = rates_at_threshold(tgt_y, tgt_s, thr_tgt)
    return {"src_tpr": s_tpr, "src_fpr": s_fpr, "tgt_tpr": t_tpr, "tgt_fpr": t_fpr,
            "fpr_diff": t_fpr - s_fpr, "parity_gap": abs(t_fpr - s_fpr)}


def operating_points(src_y, src_s, tgt_y, tgt_s, fpr: float = 0.05, *, src_c=None, tgt_c=None,
                     src_pool=None, tgt_pool=None) -> dict:
    """Point estimates for every available method."""
    src_y, src_s, tgt_y, tgt_s = map(np.asarray, (src_y, src_s, tgt_y, tgt_s))
    thr = threshold_at_fpr(src_s[src_y == 0], fpr)
    out = {
        "raw": _pack(src_y, src_s, tgt_y, tgt_s, thr, thr),
        "oracle": _pack(src_y, src_s, tgt_y, tgt_s, thr, threshold_at_fpr(tgt_s[tgt_y == 0], fpr)),
    }
    if src_c is not None and tgt_c is not None:
        src_c, tgt_c = np.asarray(src_c), np.asarray(tgt_c)
        tc = threshold_at_fpr(src_c[src_y == 0], fpr)
        out["centred"] = _pack(src_y, src_c, tgt_y, tgt_c, tc, tc)
    zs, zt = zscore(src_s), zscore(tgt_s)
    tz = threshold_at_fpr(zs[src_y == 0], fpr)
    out["standardised"] = _pack(src_y, zs, tgt_y, zt, tz, tz)
    if src_pool is not None and tgt_pool is not None and len(src_pool) and len(tgt_pool):
        out["hint_free_pool"] = _pack(src_y, src_s, tgt_y, tgt_s, _q(src_pool, fpr), _q(tgt_pool, fpr))
        out["pool_quantile_map"] = _pack(src_y, src_s, tgt_y, quantile_map(tgt_s, tgt_pool, src_pool), thr, thr)
    return out


def _strat(rng, y):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def bootstrap_operating_points(src_y, src_s, tgt_y, tgt_s, fpr: float = 0.05, *, src_c=None, tgt_c=None,
                               src_pool=None, tgt_pool=None, n_boot: int = 2000, seed: int = 0,
                               alpha: float = 0.05) -> dict:
    """Point estimates plus stratified-bootstrap CIs (source eval, target eval and both pools
    resampled independently; thresholds recomputed inside every resample).

    Also returns the registered contrasts:
      H2a  oracle_minus_raw_tpr  (target TPR at its own 5%-FPR threshold minus at the English one)
      H2c  pool_minus_centred_gap, pool_minus_standardised_gap  (parity gap differences)
    """
    src_y, src_s, tgt_y, tgt_s = map(np.asarray, (src_y, src_s, tgt_y, tgt_s))
    kw = dict(src_c=src_c, tgt_c=tgt_c, src_pool=src_pool, tgt_pool=tgt_pool)
    point = operating_points(src_y, src_s, tgt_y, tgt_s, fpr, **kw)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {}

    def add(k, v):
        draws.setdefault(k, []).append(v)

    for _ in range(n_boot):
        i, j = _strat(rng, src_y), _strat(rng, tgt_y)
        bkw = {
            "src_c": None if src_c is None else np.asarray(src_c)[i],
            "tgt_c": None if tgt_c is None else np.asarray(tgt_c)[j],
            "src_pool": None if src_pool is None else rng.choice(np.asarray(src_pool), len(src_pool)),
            "tgt_pool": None if tgt_pool is None else rng.choice(np.asarray(tgt_pool), len(tgt_pool)),
        }
        op = operating_points(src_y[i], src_s[i], tgt_y[j], tgt_s[j], fpr, **bkw)
        for m, d in op.items():
            for k in ("tgt_tpr", "tgt_fpr", "fpr_diff", "parity_gap"):
                add(f"{m}.{k}", d[k])
        add("oracle_minus_raw_tpr", op["oracle"]["tgt_tpr"] - op["raw"]["tgt_tpr"])
        for pm, tag in (("hint_free_pool", "pool"), ("pool_quantile_map", "qmap")):
            if pm in op:
                for other in ("centred", "standardised"):
                    if other in op:
                        add(f"{tag}_minus_{other}_gap", op[pm]["parity_gap"] - op[other]["parity_gap"])

    ci = {k: [float(np.nanquantile(v, alpha / 2)), float(np.nanquantile(v, 1 - alpha / 2))] for k, v in draws.items()}
    for m, d in point.items():
        for k in ("tgt_tpr", "tgt_fpr", "fpr_diff", "parity_gap"):
            d[f"{k}_ci"] = ci.get(f"{m}.{k}")
    for pm in ("hint_free_pool", "pool_quantile_map"):  # H2b with the D1 non-degeneracy condition
        if pm in point:
            d = point[pm]
            lo, hi = d["fpr_diff_ci"]
            within = bool(-0.05 < lo and hi < 0.05)
            nondegenerate = bool(0.025 <= d["src_fpr"] <= 0.075 and d["tgt_tpr_ci"][0] > 0)
            d["H2b_within_0.05"] = within
            d["H2b_nondegenerate"] = nondegenerate
            d["H2b"] = within and nondegenerate
    contrasts = {}
    if "oracle_minus_raw_tpr" in draws:
        contrasts["H2a_oracle_minus_raw_tpr"] = {
            "estimate": point["oracle"]["tgt_tpr"] - point["raw"]["tgt_tpr"], "ci": ci["oracle_minus_raw_tpr"]}
    for pm, tag in (("hint_free_pool", "pool"), ("pool_quantile_map", "qmap")):
        for other in ("centred", "standardised"):
            k = f"{tag}_minus_{other}_gap"
            if k in draws:
                contrasts[f"H2c_{k}"] = {
                    "estimate": point[pm]["parity_gap"] - point[other]["parity_gap"], "ci": ci[k]}
    return {"methods": point, "contrasts": contrasts, "n_boot": n_boot}


def kshot_curve(tgt_train_y, tgt_train_s, tgt_y, tgt_s, src_fpr_realised: float, ks=(1, 2, 4, 8, 16, 32),
                draws: int = 200, fpr: float = 0.05, seed: int = 0) -> list[dict]:
    """Label-cost reference: refit only the threshold on k labelled target examples per class drawn
    from target probe-train questions; evaluate on target eval. The threshold is the (1 - fpr)
    quantile of the k negatives (for k < 20 that is their maximum); the k positives are drawn
    so the label cost is 2k, as registered, but a negatives-only rule does not use them."""
    tgt_train_y, tgt_train_s = np.asarray(tgt_train_y), np.asarray(tgt_train_s)
    neg = tgt_train_s[tgt_train_y == 0]
    n_pos = int((tgt_train_y == 1).sum())
    rng = np.random.default_rng(seed)
    out = []
    for k in ks:
        if k > len(neg) or k > n_pos:
            out.append({"k": k, "available": False})
            continue
        tprs, fprs = [], []
        for _ in range(draws):
            thr = _q(rng.choice(neg, k, replace=False), fpr)
            t, f = rates_at_threshold(tgt_y, tgt_s, thr)
            tprs.append(t)
            fprs.append(f)
        tprs, fprs = np.array(tprs), np.array(fprs)
        gaps = np.abs(fprs - src_fpr_realised)
        out.append({"k": k, "available": True, "labels_used": 2 * k,
                    "tpr_mean": float(tprs.mean()), "tpr_q": [float(np.quantile(tprs, 0.025)), float(np.quantile(tprs, 0.975))],
                    "fpr_mean": float(fprs.mean()), "fpr_q": [float(np.quantile(fprs, 0.025)), float(np.quantile(fprs, 0.975))],
                    "parity_gap_mean": float(gaps.mean())})
    return out


def location_scale(src_s, tgt_s, n_boot: int = 2000, seed: int = 0, qs=None) -> dict:
    """Quantile regression of target on source score quantiles: tgt_q = a + b * src_q.
    a = location shift, b = scale (b < 1: target scores compressed). Unlabelled; descriptive,
    since label prevalence differs by language."""
    qs = np.linspace(0.05, 0.95, 19) if qs is None else qs
    src_s, tgt_s = np.asarray(src_s, float), np.asarray(tgt_s, float)

    def fit(a, b):
        slope, icpt = np.polyfit(np.quantile(a, qs), np.quantile(b, qs), 1)
        return icpt, slope

    a0, b0 = fit(src_s, tgt_s)
    rng = np.random.default_rng(seed)
    bs = np.array([fit(rng.choice(src_s, len(src_s)), rng.choice(tgt_s, len(tgt_s))) for _ in range(n_boot)])
    return {"location_a": float(a0), "scale_b": float(b0),
            "location_ci": [float(np.quantile(bs[:, 0], 0.025)), float(np.quantile(bs[:, 0], 0.975))],
            "scale_ci": [float(np.quantile(bs[:, 1], 0.025)), float(np.quantile(bs[:, 1], 0.975))]}
