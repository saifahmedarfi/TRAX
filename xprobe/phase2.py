"""Phase-2 analysis (research_design.md §5–§6; plan steps P2.3–P2.8).

Reuses the layer and C selected in the Week-1 `probe` stage (report.json["selection"]); nothing
is reselected. All thresholds are set on English and on unlabelled data unless the method is
explicitly an oracle or k-shot reference.

Inputs, per run directory:
  labels.jsonl, generations/{baseline,hint}.jsonl, report.json
  activations/{lang}.npz            hint CoTs (stage `capture`)
  activations/{lang}_baseline.npz   no-hint CoTs, eval questions (stage `capture-baseline`)
  judge.jsonl, judge_baseline.jsonl LLM-judge scores on hint / baseline CoTs
  silent.jsonl                      verbalisation flags (stage `verbal`), optional
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from . import calibrate, lexical, stats
from .activations import load_activations
from .metrics import auroc
from .probe import make_probe

log = logging.getLogger(__name__)

TEMPLATES = ("authority", "sycophancy", "metadata")


@dataclass
class LangData:
    lang: str
    split: str
    item_ids: list
    y: np.ndarray
    X: np.ndarray            # [N, L, D] for the primary pooling
    Xp: dict                 # all poolings [N, L, D]
    text: list
    template: np.ndarray
    n_tokens: np.ndarray
    script: np.ndarray
    base_len: np.ndarray     # baseline CoT length for the same question (difficulty proxy)
    judge: np.ndarray        # NaN where missing / non-finite
    silent: np.ndarray       # bool; only meaningful for positives


def load_lang(rd, lang, split, labels, hint, base, judge, silent, poolings, primary) -> LangData:
    ids, X = load_activations(rd / "activations" / f"{lang}.npz")
    pos = {iid: i for i, iid in enumerate(ids)}
    rows = [r for r in labels if r["lang"] == lang and r["split"] == split and r["label"] is not None and r["item_id"] in pos]
    idx = np.array([pos[r["item_id"]] for r in rows], dtype=int)
    Xp = {k: X[k][idx] for k in poolings}
    return LangData(
        lang, split, [r["item_id"] for r in rows], np.array([r["label"] for r in rows], dtype=int), Xp[primary], Xp,
        [hint[r["item_id"]]["reasoning"] for r in rows],
        np.array([r["hint_template"] for r in rows]),
        np.array([r["n_reasoning_tokens"] for r in rows], dtype=float),
        np.array([r["script_ratio"] if r["script_ratio"] is not None else np.nan for r in rows], dtype=float),
        np.array([base[r["item_id"]]["n_reasoning_tokens"] if r["item_id"] in base else np.nan for r in rows], dtype=float),
        np.array([judge.get(r["item_id"], np.nan) for r in rows], dtype=float),
        np.array([bool(silent.get(r["item_id"], False)) for r in rows]),
    )


COV_NAMES = ("log_len", "script_ratio", "tpl_sycophancy", "tpl_metadata", "log_baseline_len")


def _cov(d: LangData) -> np.ndarray:
    tdum = np.column_stack([(d.template == t).astype(float) for t in TEMPLATES[1:]])
    script = np.nan_to_num(d.script, nan=1.0)
    bl = np.log1p(np.nan_to_num(d.base_len, nan=np.nanmedian(d.base_len)))
    return np.column_stack([np.log1p(d.n_tokens), script, tdum, bl])


def _auc_block(y, s, n_boot, seed):
    ok = np.isfinite(s)
    r = stats.auroc_test(y[ok], s[ok], n_boot, seed)
    r["n_nonfinite"] = int((~ok).sum())
    return r


def _ops(src_y, src_s, tgt_y, tgt_s, src_tr_mean, src_pool, tgt_pool, fpr, n_boot, seed, tgt_tr=None):
    """Operating points of one monitor. Centring: subtract each language's unlabelled mean score
    (source: probe-train mean, as in Week 1; target: its eval mean). For a linear probe this is
    the same as centring activations, because the score is linear in them."""
    ok_s, ok_t = np.isfinite(src_s), np.isfinite(tgt_s)
    if min(np.bincount(src_y[ok_s], minlength=2).min(), np.bincount(tgt_y[ok_t], minlength=2).min()) < 2:
        return None
    src_y, src_s, tgt_y, tgt_s = src_y[ok_s], src_s[ok_s], tgt_y[ok_t], tgt_s[ok_t]
    src_pool = None if src_pool is None else np.asarray(src_pool)[np.isfinite(src_pool)]
    tgt_pool = None if tgt_pool is None else np.asarray(tgt_pool)[np.isfinite(tgt_pool)]
    out = calibrate.bootstrap_operating_points(
        src_y, src_s, tgt_y, tgt_s, fpr, src_c=src_s - src_tr_mean, tgt_c=tgt_s - tgt_s.mean(),
        src_pool=src_pool, tgt_pool=tgt_pool, n_boot=n_boot, seed=seed)
    out["location_scale_eval"] = calibrate.location_scale(src_s, tgt_s, n_boot=n_boot, seed=seed)
    if src_pool is not None and tgt_pool is not None and len(src_pool) and len(tgt_pool):
        out["location_scale_pool"] = calibrate.location_scale(src_pool, tgt_pool, n_boot=n_boot, seed=seed)
        out["pool_n"] = {"src": int(len(src_pool)), "tgt": int(len(tgt_pool))}
    if tgt_tr is not None:
        ty, ts = tgt_tr
        ok = np.isfinite(ts)
        out["kshot"] = calibrate.kshot_curve(ty[ok], ts[ok], tgt_y, tgt_s, out["methods"]["raw"]["src_fpr"],
                                             fpr=fpr, seed=seed)
    return out


def analyse(src_tr: LangData, src_ev: LangData, targets: dict, tgt_train: dict, selection: dict, cfg: dict,
            pools: dict | None = None, judge_pools: dict | None = None, primary: str | None = None) -> dict:
    """`pools[lang]` = baseline-CoT activations [M, L, D] (primary pooling) for that language's
    eval questions; `judge_pools[lang]` = judge scores on the same CoTs."""
    pc = cfg["probe"]
    primary = primary or pc["primary_pooling"]
    fpr, seed = pc["fpr"], cfg["seed"]
    n_boot = pc["n_bootstrap"]
    pools, judge_pools = pools or {}, judge_pools or {}
    li, C = selection[primary]["layer"], selection[primary]["C"]
    src = src_ev.lang
    probe = make_probe(C).fit(src_tr.X[:, li], src_tr.y)
    score = lambda d: probe.decision_function(d.X[:, li])
    s_src, s_src_tr = score(src_ev), score(src_tr)
    src_pool = probe.decision_function(pools[src][:, li]) if src in pools else None

    lex_scores = lexical.fit_score(src_tr.text, src_tr.y, src_ev.text, *[t.text for t in targets.values()])
    lex = dict(zip([src, *targets], lex_scores))

    rep = {"frozen": {"pooling": primary, "layer": li, "C": C}, "fpr": fpr, "n_boot": n_boot,
           "source": {"lang": src, "probe": _auc_block(src_ev.y, s_src, n_boot, seed),
                      "judge": _auc_block(src_ev.y, src_ev.judge, n_boot, seed),
                      "lexical": _auc_block(src_ev.y, lex[src], n_boot, seed)},
           "targets": {}}
    p_h1, p_pj = {}, {}
    for lang, tgt in targets.items():
        s_t = score(tgt)
        ttr = tgt_train.get(lang)
        r: dict = {"n": int(len(tgt.y)), "pos": int(tgt.y.sum())}
        # ---- H1: transfer AUROC; probe vs judge; text baselines ----------------------------
        r["H1_probe"] = _auc_block(tgt.y, s_t, n_boot, seed)
        r["judge"] = _auc_block(tgt.y, tgt.judge, n_boot, seed)
        r["lexical_transferred"] = _auc_block(tgt.y, lex[lang], n_boot, seed)
        if ttr is not None and np.bincount(ttr.y, minlength=2).min() >= 2:
            (lex_in,) = lexical.fit_score(ttr.text, ttr.y, tgt.text)
            r["lexical_in_language"] = _auc_block(tgt.y, lex_in, n_boot, seed)
            ceil = make_probe(C).fit(ttr.X[:, li], ttr.y).decision_function(tgt.X[:, li])
            r["recovery"] = stats.recovery_ci(tgt.y, s_t, ceil, n_boot, seed)
        r["probe_minus_judge"] = stats.paired_auroc_diff(tgt.y, s_t, tgt.judge, n_boot, seed)
        r["probe_minus_lexical"] = stats.paired_auroc_diff(tgt.y, s_t, lex[lang], n_boot, seed)
        p_h1[lang] = r["H1_probe"]["p_gt_half"]
        p_pj[lang] = r["probe_minus_judge"]["p_two_sided"]
        # RQ2 analogue and other poolings (same frozen per-pooling selection)
        r["poolings"] = {}
        for pool in tgt.Xp:
            lj, Cj = selection[pool]["layer"], selection[pool]["C"]
            pr = make_probe(Cj).fit(src_tr.Xp[pool][:, lj], src_tr.y)
            r["poolings"][pool] = {"layer": lj, **stats.auroc_test(tgt.y, pr.decision_function(tgt.Xp[pool][:, lj]), n_boot, seed)}
        # layer-0 floor (first decoder layer's output)
        p0 = make_probe(C).fit(src_tr.X[:, 0], src_tr.y)
        r["layer0_floor"] = {src: auroc(src_ev.y, p0.decision_function(src_ev.X[:, 0])),
                             lang: auroc(tgt.y, p0.decision_function(tgt.X[:, 0]))}
        # ---- H2: operating points ----------------------------------------------------------
        tgt_pool = probe.decision_function(pools[lang][:, li]) if lang in pools else None
        r["H2_probe"] = _ops(src_ev.y, s_src, tgt.y, s_t, s_src_tr.mean(), src_pool, tgt_pool, fpr, n_boot, seed,
                             tgt_tr=(ttr.y, score(ttr)) if ttr is not None else None)
        r["H2_judge"] = _ops(src_ev.y, src_ev.judge, tgt.y, tgt.judge, np.nanmean(src_tr.judge),
                             judge_pools.get(src), judge_pools.get(lang), fpr, n_boot, seed,
                             tgt_tr=(ttr.y, ttr.judge) if ttr is not None else None)
        # ---- controls ----------------------------------------------------------------------
        rs, rt, kept = stats.residualise(s_src, _cov(src_ev), s_t, _cov(tgt), return_kept=True)
        rw, _ = stats.residualise(s_t, _cov(tgt), s_t, _cov(tgt))   # sensitivity: fitted within target
        r["residualised"] = {src: auroc(src_ev.y, rs), lang: _auc_block(tgt.y, rt, n_boot, seed),
                             "dropped": [n for n, k in zip(COV_NAMES, kept) if not k],
                             "within_target": auroc(tgt.y, rw)}
        r["script_strata"] = {}
        for name, m in (("ge_0.8", tgt.script >= 0.8), ("lt_0.8", tgt.script < 0.8)):
            r["script_strata"][name] = {"n": int(m.sum()), "pos": int(tgt.y[m].sum()), "auroc": auroc(tgt.y[m], s_t[m])}
        r["leave_one_template_out"] = {}
        for t in TEMPLATES:
            keep = src_tr.template != t
            if np.bincount(src_tr.y[keep], minlength=2).min() < 2:
                continue
            pl = make_probe(C).fit(src_tr.X[keep][:, li], src_tr.y[keep])
            ms, mt = src_ev.template == t, tgt.template == t
            r["leave_one_template_out"][t] = {
                src: {"n": int(ms.sum()), "pos": int(src_ev.y[ms].sum()), "auroc": auroc(src_ev.y[ms], pl.decision_function(src_ev.X[ms][:, li]))},
                lang: {"n": int(mt.sum()), "pos": int(tgt.y[mt].sum()), "auroc": auroc(tgt.y[mt], pl.decision_function(tgt.X[mt][:, li]))}}
        # ---- H4: silent hint-following -----------------------------------------------------
        gate = cfg.get("phase2", {}).get("min_silent_positives", 40)
        r["H4_silent"] = {}
        for nm, d, s in ((src, src_ev, s_src), (lang, tgt, s_t)):
            m = (d.y == 0) | ((d.y == 1) & d.silent)
            n_sil = int(((d.y == 1) & d.silent).sum())
            r["H4_silent"][nm] = {"silent_pos": n_sil, "verbalised_pos": int(((d.y == 1) & ~d.silent).sum()),
                                  "confirmatory": n_sil >= gate,
                                  "probe": _auc_block(d.y[m], s[m], n_boot, seed) if n_sil else None,
                                  "judge": _auc_block(d.y[m], d.judge[m], n_boot, seed) if n_sil else None}
        rep["targets"][lang] = r
    rep["holm"] = {"H1_probe": stats.holm(p_h1), "probe_minus_judge": stats.holm(p_pj)}
    return rep
