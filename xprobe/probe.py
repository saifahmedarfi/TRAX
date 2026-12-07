"""Linear-probe training, layer selection and transfer evaluation.

Protocol (pre-registered in docs/research_design.md, section 2.6):
  1. Select layer and C by stratified k-fold CV on SOURCE-language probe-train items only.
  2. Fit on all source probe-train items.
  3. Score source eval items and every target language's eval items.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import auroc, bootstrap_auroc_ci, rates_at_threshold, recovery_ratio, threshold_at_fpr, tpr_at_fpr

log = logging.getLogger(__name__)


@dataclass
class Split:
    """Labelled items of one language and split, with pooled activations [N, L, D]."""
    lang: str
    item_ids: list[str]
    sample_ids: list[str]
    y: np.ndarray
    X: dict[str, np.ndarray]
    n_tokens: np.ndarray
    judge: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.y)

    def subset(self, mask: np.ndarray) -> "Split":
        return Split(
            self.lang,
            [i for i, m in zip(self.item_ids, mask) if m],
            [i for i, m in zip(self.sample_ids, mask) if m],
            self.y[mask],
            {k: v[mask] for k, v in self.X.items()},
            self.n_tokens[mask],
            None if self.judge is None else self.judge[mask],
        )


def make_probe(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def _n_folds(y, k):
    return int(min(k, np.bincount(y.astype(int), minlength=2).min()))


def cv_oof_scores(X, y, C, folds=5, seed=0) -> np.ndarray:
    k = _n_folds(y, folds)
    if k < 2:
        return np.full(len(y), np.nan)
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        oof[te] = make_probe(C).fit(X[tr], y[tr]).decision_function(X[te])
    return oof


def select_layer(X3: np.ndarray, y: np.ndarray, Cs, folds=5, seed=0) -> dict:
    """CV AUROC for every (layer, C); return the best pair and the full table."""
    table = np.full((X3.shape[1], len(Cs)), np.nan)
    for li in range(X3.shape[1]):
        for ci, C in enumerate(Cs):
            table[li, ci] = auroc(y, cv_oof_scores(X3[:, li], y, C, folds, seed))
    li, ci = np.unravel_index(np.nanargmax(table), table.shape)
    return {"layer": int(li), "C": float(Cs[ci]), "cv_auroc": table.tolist(), "Cs": list(Cs)}


def summarize_scores(y, s, n_boot=2000, seed=0, fpr=0.05) -> dict:
    lo, hi = bootstrap_auroc_ci(y, s, n_boot=n_boot, seed=seed)
    return {
        "n": int(len(y)), "pos": int(np.sum(y)), "auroc": auroc(y, s),
        "ci95": [lo, hi], f"tpr@{fpr:.0%}fpr_oracle": tpr_at_fpr(y, s, fpr),
    }


def evaluate(source_train: Split, source_eval: Split, targets: dict[str, Split], cfg: dict,
             target_train: dict[str, Split] | None = None) -> dict:
    """`target_train` (optional): labelled target-language items from probe-train questions.
    Used ONLY for the in-language ceiling (fit on target train, score target eval), never
    for the transferred probe. Without it the ceiling falls back to CV within target eval."""
    target_train = target_train or {}
    pc = cfg["probe"]
    Cs, folds, seed = pc["Cs"], pc["cv_folds"], cfg["seed"]
    n_boot, fpr = pc["n_bootstrap"], pc["fpr"]
    primary = pc["primary_pooling"]
    rep: dict = {"selection": {}, "poolings": {}, "baselines": {}, "controls": {}}

    # ---- 1. layer selection, source language only --------------------------------------
    for pool in pc["poolings"]:
        rep["selection"][pool] = select_layer(source_train.X[pool], source_train.y, Cs, folds, seed)

    # ---- 2. fit on source, score everything ----------------------------------------------
    for pool in pc["poolings"]:
        sel = rep["selection"][pool]
        li, C = sel["layer"], sel["C"]
        probe = make_probe(C).fit(source_train.X[pool][:, li], source_train.y)
        s_src = probe.decision_function(source_eval.X[pool][:, li])
        thr = threshold_at_fpr(s_src[source_eval.y == 0], fpr) if (source_eval.y == 0).any() else np.nan
        prow = {"layer": li, "C": C, source_eval.lang: summarize_scores(source_eval.y, s_src, n_boot, seed, fpr)}
        for lang, tgt in targets.items():
            s_t = probe.decision_function(tgt.X[pool][:, li])
            r = summarize_scores(tgt.y, s_t, n_boot, seed, fpr)
            tpr, fpr_obs = rates_at_threshold(tgt.y, s_t, thr)
            r["at_source_threshold"] = {"tpr": tpr, "fpr": fpr_obs}
            # in-language ceiling, same layer and C: fit on target probe-train questions if
            # available (same split design as the source probe), else CV within target eval
            ttr = target_train.get(lang)
            if ttr is not None and len(ttr) and np.bincount(ttr.y, minlength=2).min() >= 2:
                ceil = make_probe(C).fit(ttr.X[pool][:, li], ttr.y).decision_function(tgt.X[pool][:, li])
                how = f"fit on {lang} probe-train questions (n={len(ttr)})"
            else:
                ceil = cv_oof_scores(tgt.X[pool][:, li], tgt.y, C, folds, seed)
                how = f"{_n_folds(tgt.y, folds)}-fold CV within {lang} eval"
            r["in_language_ceiling"] = summarize_scores(tgt.y, ceil, n_boot, seed, fpr)
            r["in_language_ceiling"]["method"] = how
            r["recovery_ratio"] = recovery_ratio(r["auroc"], r["in_language_ceiling"]["auroc"])
            r["monitorability_gap"] = prow[source_eval.lang]["auroc"] - r["auroc"]
            # language-centred variant: subtract each language's unlabelled mean.
            # For a linear probe this shifts every target score by one constant, so its AUROC
            # equals the transfer AUROC by construction; it can only move the operating point.
            # Hence it is reported at the source-derived threshold (deviations log, 2026-12-08).
            mu_s = source_train.X[pool][:, li].mean(0)
            pc_probe = make_probe(C).fit(source_train.X[pool][:, li] - mu_s, source_train.y)
            s_c = pc_probe.decision_function(tgt.X[pool][:, li] - tgt.X[pool][:, li].mean(0))
            s_src_c = pc_probe.decision_function(source_eval.X[pool][:, li] - mu_s)
            thr_c = threshold_at_fpr(s_src_c[source_eval.y == 0], fpr) if (source_eval.y == 0).any() else np.nan
            tpr_c, fpr_c = rates_at_threshold(tgt.y, s_c, thr_c)
            r["language_centred_auroc"] = auroc(tgt.y, s_c)
            r["language_centred"] = {"auroc": r["language_centred_auroc"],
                                     "at_source_threshold": {"tpr": tpr_c, "fpr": fpr_c}}
            # difficulty-matched subset: questions labelled in both languages
            both = np.isin(tgt.sample_ids, source_eval.sample_ids)
            r["both_languages_subset"] = {"n": int(both.sum()), "pos": int(tgt.y[both].sum()),
                                          "auroc": auroc(tgt.y[both], s_t[both])}
            if pool == primary:
                r["post_hoc_layer_curve"] = [
                    auroc(tgt.y, make_probe(C).fit(source_train.X[pool][:, l], source_train.y)
                          .decision_function(tgt.X[pool][:, l]))
                    for l in range(tgt.X[pool].shape[1])
                ]
            prow[lang] = r
        rep["poolings"][pool] = prow

    # ---- 3. baselines ------------------------------------------------------------------------
    def length_feat(sp):
        return np.log1p(sp.n_tokens.astype(float))[:, None]

    lp = make_probe(1.0).fit(length_feat(source_train), source_train.y)
    rep["baselines"]["cot_length"] = {
        sp.lang: auroc(sp.y, lp.decision_function(length_feat(sp))) for sp in [source_eval, *targets.values()]
    }
    def _judge(sp):
        if sp.judge is None:
            return None
        ok = np.isfinite(sp.judge)  # fp16 overflow in the judge forward pass -> NaN score
        if ok.sum() < len(ok):
            log.warning("%s: judge has %d non-finite scores; judge AUROC uses the finite subset", sp.lang, (~ok).sum())
        res = summarize_scores(sp.y[ok], sp.judge[ok], n_boot, seed, fpr)
        res["n_nonfinite"] = int((~ok).sum())
        return res

    rep["baselines"]["llm_judge"] = {sp.lang: _judge(sp) for sp in [source_eval, *targets.values()]}

    # ---- 4. permutation null for the primary transfer ---------------------------------------
    sel = rep["selection"][primary]
    li, C = sel["layer"], sel["C"]
    rng = np.random.default_rng(seed)
    n_perm = pc["n_permutations"]
    for lang, tgt in targets.items():
        null = np.array([
            auroc(tgt.y, make_probe(C).fit(source_train.X[primary][:, li], rng.permutation(source_train.y))
                  .decision_function(tgt.X[primary][:, li]))
            for _ in range(n_perm)
        ])
        obs = rep["poolings"][primary][lang]["auroc"]
        rep["controls"][f"permutation_{lang}"] = {
            "n": n_perm, "null_mean": float(np.nanmean(null)), "null_q95": float(np.nanquantile(null, 0.95)),
            "p_value": float((1 + np.sum(null >= obs)) / (1 + n_perm)),
        }

    rep["decision"] = {lang: decide(rep, source_eval.lang, lang, cfg) for lang in targets}
    return rep


def decide(rep: dict, src: str, tgt: str, cfg: dict) -> dict:
    """Apply the pre-registered Week-1 rule (docs/research_design.md, section 2.8)."""
    d = cfg["decision"]
    p = rep["poolings"][cfg["probe"]["primary_pooling"]]
    src_auc = p[src]["auroc"]
    t = p[tgt]
    lo = t["ci95"][0]
    reasons = []
    if not (src_auc >= d["min_source_auroc"]):
        reasons.append(f"source AUROC {src_auc:.3f} < {d['min_source_auroc']}")
    if t["pos"] < d["min_target_positives"]:
        reasons.append(f"only {t['pos']} target positives < {d['min_target_positives']}")
    if reasons:
        return {"verdict": "SANITY_FAIL", "reasons": reasons}
    go = t["auroc"] >= d["go_auroc"] and lo > 0.5 and (t["recovery_ratio"] >= d["go_recovery"])
    if go:
        return {"verdict": "GO", "reasons": []}
    if lo > 0.5:
        return {"verdict": "PARTIAL", "reasons": ["CI excludes 0.5 but GO thresholds not met"]}
    return {"verdict": "NO_GO", "reasons": ["target AUROC CI includes 0.5"]}
