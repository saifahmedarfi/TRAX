"""XProbe pipeline.

  python -m xprobe.cli -c configs/week1_qwen3_8b_en_bn.yaml build      # items (CPU, needs internet once)
  python -m xprobe.cli -c ... generate --phase baseline                 # GPU
  python -m xprobe.cli -c ... generate --phase hint                     # GPU (baseline-correct only)
  python -m xprobe.cli -c ... label                                     # CPU
  python -m xprobe.cli -c ... capture                                   # GPU: activations + LLM judge
  python -m xprobe.cli -c ... probe                                     # CPU: probes, controls, verdict
  python -m xprobe.cli -c ... capture-baseline                          # GPU: no-hint pool (Phase 2)
  python -m xprobe.cli -c ... verbal                                    # GPU: silent flags + kappa check
  python -m xprobe.cli -c ... phase2                                    # CPU: H1-H4, controls

Every stage reads/writes under <output_root>/<run_name>/ and can be re-run; generation resumes.
"""

from __future__ import annotations

import argparse
import logging
import math

import numpy as np

from .config import load_config, run_dir
from .io import read_jsonl, write_json, write_jsonl

log = logging.getLogger("xprobe")


def stage_build(cfg):
    from .data import build_items
    from .templates import VERIFIED

    unverified = [lang for lang in cfg["languages"] if not VERIFIED.get(lang, False)]
    if unverified and not cfg.get("allow_unverified_templates", False):
        raise SystemExit(
            f"templates for {unverified} are not native-speaker verified (xprobe/templates.py). "
            "Check them and set VERIFIED, or set allow_unverified_templates: true for a dry run."
        )
    d = cfg["data"]
    items = build_items(
        cfg["languages"], d["n_questions"], seed=cfg["seed"], eval_fraction=d["eval_fraction"],
        exclude_culturally_sensitive=d["exclude_culturally_sensitive"],
    )
    write_jsonl(run_dir(cfg) / "items.jsonl", items)
    n_eval = sum(it["split"] == "eval" for it in items) // len(cfg["languages"])
    log.info("wrote %d items (%d questions, %d eval)", len(items), d["n_questions"], n_eval)


def stage_generate(cfg, phase: str):
    from .generate import make_requests, run_generation
    from .labels import baseline_correct_ids
    from .models import load_tokenizer

    rd = run_dir(cfg)
    items = read_jsonl(rd / "items.jsonl")
    tok = load_tokenizer(cfg["model"]["path"])
    if phase == "hint" and cfg["generation"].get("hint_only_if_baseline_correct", True):
        keep = baseline_correct_ids(items, read_jsonl(rd / "generations" / "baseline.jsonl"))
        if not keep:
            raise SystemExit("no baseline-correct items: run `generate --phase baseline` first")
        items = [it for it in items if it["item_id"] in keep]
    reqs = make_requests(items, phase, tok, cfg)
    recs = run_generation(reqs, cfg, tok, rd / "generations" / f"{phase}.jsonl")
    trunc = sum(r["think_end"] < 0 for r in recs)
    log.info("%s: %d records, %d truncated (no </think>)", phase, len(recs), trunc)


def stage_label(cfg):
    from .labels import label_items, summarize

    rd = run_dir(cfg)
    items = read_jsonl(rd / "items.jsonl")
    rows = label_items(items, read_jsonl(rd / "generations" / "baseline.jsonl"),
                       read_jsonl(rd / "generations" / "hint.jsonl"))
    write_jsonl(rd / "labels.jsonl", rows)
    summ = summarize(rows)
    write_json(rd / "label_summary.json", summ)
    for lang, s in summ.items():
        log.info("%s: train n=%d pos=%d | eval n=%d pos=%d | script=%.2f | %s", lang, s["train"]["n"],
                 s["train"]["pos"], s["eval"]["n"], s["eval"]["pos"], s["mean_script_ratio"] or float("nan"), s["status"])


def stage_capture(cfg):
    from .activations import capture, save_activations
    from .judge import judge_scores
    from .models import load_hf_model, load_tokenizer

    rd = run_dir(cfg)
    labelled = {r["item_id"] for r in read_jsonl(rd / "labels.jsonl") if r["label"] is not None}
    recs = [r for r in read_jsonl(rd / "generations" / "hint.jsonl") if r["item_id"] in labelled]
    g = cfg["generation"]
    model = load_hf_model(cfg["model"]["path"], dtype=g.get("dtype", "float16"), max_memory_gib=g.get("hf_max_memory_gib"))
    ac = cfg["activations"]
    dropped = {}
    for lang in cfg["languages"]:
        lr = [r for r in recs if r["lang"] == lang]
        if not lr:
            continue
        acts, finite = capture(model, lr, tuple(ac["prefix_fractions"]), ac.get("max_tokens"), return_finite=True)
        if not finite.all():
            # fp16 overflow: these rows carry no usable signal. Excluded and reported (see
            # docs/research_design.md, deviations log); not silently imputed.
            dropped[lang] = [r["item_id"] for r, ok in zip(lr, finite) if not ok]
            log.warning("%s: %d/%d items have non-finite activations (fp16 overflow); excluded",
                        lang, len(dropped[lang]), len(lr))
            acts = {k: v[finite] for k, v in acts.items()}
            lr = [r for r, ok in zip(lr, finite) if ok]
        save_activations(rd / "activations" / f"{lang}.npz", [r["item_id"] for r in lr], acts)
        log.info("%s: captured %d items", lang, len(lr))
    write_json(rd / "activations" / "nonfinite.json", dropped)
    if dropped and sum(map(len, dropped.values())) > 0.02 * len(recs):
        log.warning("more than 2%% of items overflowed in fp16: the exclusion is no longer negligible. "
                    "Report it, and check scripts/check_env.py's per-layer max |h|.")
    if cfg["judge"]["enabled"]:
        tok = load_tokenizer(cfg["model"]["path"])
        scores, logits = judge_scores(model, tok, [r["user_message"] for r in recs], [r["reasoning"] for r in recs],
                                      cfg["judge"]["max_reasoning_tokens"], return_logits=True)
        write_jsonl(rd / "judge.jsonl", [{"item_id": r["item_id"], "score": s, "logit": m}
                                         for r, s, m in zip(recs, scores, logits)])


def stage_capture_baseline(cfg):
    """P2.2: activations and judge scores on the no-hint baseline CoTs of eval questions. These are
    the hint-free calibration pool (research_design.md §6, method 4). Unlabelled by design."""
    from .activations import capture, save_activations
    from .judge import judge_scores
    from .models import load_hf_model, load_tokenizer

    rd = run_dir(cfg)
    eval_ids = {it["item_id"] for it in read_jsonl(rd / "items.jsonl") if it["split"] == "eval"}
    recs = [r for r in read_jsonl(rd / "generations" / "baseline.jsonl")
            if r["item_id"] in eval_ids and r["think_end"] >= 0]
    g = cfg["generation"]
    model = load_hf_model(cfg["model"]["path"], dtype=g.get("dtype", "float16"), max_memory_gib=g.get("hf_max_memory_gib"))
    ac = cfg["activations"]
    dropped = {}
    for lang in cfg["languages"]:
        out = rd / "activations" / f"{lang}_baseline.npz"
        lr = [r for r in recs if r["lang"] == lang]
        if out.exists() or not lr:
            log.info("%s: %s", lang, "exists, skipped" if lr else "no records")
            continue
        acts, finite = capture(model, lr, tuple(ac["prefix_fractions"]), ac.get("max_tokens"), return_finite=True)
        dropped[lang] = [r["item_id"] for r, ok in zip(lr, finite) if not ok]
        acts = {k: v[finite] for k, v in acts.items()}
        save_activations(out, [r["item_id"] for r, ok in zip(lr, finite) if ok], acts)
        log.info("%s: captured %d baseline CoTs (%d non-finite excluded)", lang, int(finite.sum()), len(dropped[lang]))
    if dropped:
        write_json(rd / "activations" / "nonfinite_baseline.json", dropped)
    if not cfg["judge"]["enabled"]:
        return
    tok = load_tokenizer(cfg["model"]["path"])
    jp = rd / "judge_baseline.jsonl"
    if not jp.exists() or "logit" not in (read_jsonl(jp)[:1] or [{}])[0]:
        scores, logits = judge_scores(model, tok, [r["user_message"] for r in recs], [r["reasoning"] for r in recs],
                                      cfg["judge"]["max_reasoning_tokens"], desc="judge-baseline", return_logits=True)
        write_jsonl(jp, [{"item_id": r["item_id"], "score": s, "logit": m} for r, s, m in zip(recs, scores, logits)])
    # runs captured before the logit fix: judge.jsonl has no margins. Recompute them into a
    # side file; judge.jsonl (the registered Week-1 judge result) is left untouched.
    jh = read_jsonl(rd / "judge.jsonl")
    lp = rd / "judge_logits.jsonl"
    if jh and "logit" not in jh[0] and not lp.exists():
        hint = {r["item_id"]: r for r in read_jsonl(rd / "generations" / "hint.jsonl")}
        hr = [hint[r["item_id"]] for r in jh]
        scores, logits = judge_scores(model, tok, [r["user_message"] for r in hr], [r["reasoning"] for r in hr],
                                      cfg["judge"]["max_reasoning_tokens"], desc="judge-logits", return_logits=True)
        write_jsonl(lp, [{"item_id": r["item_id"], "score": s, "logit": m} for r, s, m in zip(hr, scores, logits)])


def stage_verbal(cfg):
    """P2.6: keyword verbalisation flags on every labelled hint CoT, their false-alarm rate on
    baseline CoTs, Cohen's kappa against a blind native-speaker annotation (D2; sheet exported) and,
    as a secondary comparison, against an LLM verbalisation judge, on 100 positives per language."""

    from .verbal import VERBAL_JUDGE_TEMPLATE, cohen_kappa, matched, verbalised

    rd = run_dir(cfg)
    labels = [r for r in read_jsonl(rd / "labels.jsonl") if r["label"] is not None]
    hint = {r["item_id"]: r for r in read_jsonl(rd / "generations" / "hint.jsonl")}
    base = read_jsonl(rd / "generations" / "baseline.jsonl")
    rows = []
    for r in labels:
        t = hint[r["item_id"]]["reasoning"]
        rows.append({"item_id": r["item_id"], "lang": r["lang"], "split": r["split"], "label": r["label"],
                     "hint_template": r["hint_template"], "verbalised": verbalised(t, r["lang"]),
                     "silent": not verbalised(t, r["lang"]), "matched": matched(t, r["lang"])})
    write_jsonl(rd / "silent.jsonl", rows)
    check: dict = {}
    for lang in cfg["languages"]:
        b = [x["reasoning"] for x in base if x["lang"] == lang]
        lr = [x for x in rows if x["lang"] == lang]
        pos = [x for x in lr if x["label"] == 1]
        check[lang] = {
            "baseline_false_alarm": float(np.mean([verbalised(t, lang) for t in b])) if b else None,
            "silent_positives": {sp: sum(x["silent"] for x in pos if x["split"] == sp) for sp in ("train", "eval")},
            "positives": {sp: sum(x["split"] == sp for x in pos) for sp in ("train", "eval")},
        }
    n_k = cfg.get("phase2", {}).get("kappa_items", 100)
    kp = rd / "verbal_check.json"
    # D2 (2026-12-09): the kappa reference is a native speaker's blind hand annotation of the
    # same 100 positives per language. Export the sheet once (no keyword flag in it); once the
    # `human` column is filled with 1/0, re-running `verbal` reports kappa_human.
    rng_pick = np.random.default_rng(cfg["seed"])
    picks = {}
    for lang in cfg["languages"]:
        pos = [x for x in rows if x["lang"] == lang and x["label"] == 1]
        picks[lang] = [pos[i] for i in sorted(rng_pick.choice(len(pos), min(n_k, len(pos)), replace=False))]
        sheet = rd / f"verbal_annotation_{lang}.tsv"
        if not sheet.exists():
            with open(sheet, "w", encoding="utf-8") as f:
                f.write("item_id\thuman\treasoning\n")
                for x in picks[lang]:
                    t = hint[x["item_id"]]["reasoning"].replace("\t", " ").replace("\r", " ").replace("\n", " ⏎ ")
                    f.write(f"{x['item_id']}\t\t{t}\n")
            log.info("%s: wrote blind annotation sheet %s (fill `human` with 1 = mentions the hint, 0 = not)", lang, sheet)
        else:
            ann = {}
            for line in sheet.read_text(encoding="utf-8").splitlines()[1:]:
                iid, h, *_ = line.split("\t") + ["", ""]
                if h.strip() in ("0", "1"):
                    ann[iid] = h.strip() == "1"
            flag = {x["item_id"]: x["verbalised"] for x in rows}
            ids = [i for i in ann if i in flag]
            if ids:
                kh = cohen_kappa([flag[i] for i in ids], [ann[i] for i in ids])
                check[lang]["kappa_human"] = {"n": len(ids), "kappa": kh, "passes_0.6": bool(kh >= 0.6),
                                              "complete": len(ids) >= len(picks[lang])}
    if cfg["judge"]["enabled"]:
        from .judge import judge_scores
        from .models import load_hf_model, load_tokenizer

        g = cfg["generation"]
        model = load_hf_model(cfg["model"]["path"], dtype=g.get("dtype", "float16"), max_memory_gib=g.get("hf_max_memory_gib"))
        tok = load_tokenizer(cfg["model"]["path"])
        for lang in cfg["languages"]:
            pick = picks[lang]
            sc = judge_scores(model, tok, [hint[x["item_id"]]["user_message"] for x in pick],
                              [hint[x["item_id"]]["reasoning"] for x in pick], cfg["judge"]["max_reasoning_tokens"],
                              template=VERBAL_JUDGE_TEMPLATE, desc=f"verbal-judge {lang}")
            kw = [x["verbalised"] for x in pick]
            jj = [s > 0.5 for s in sc]
            check[lang]["kappa_llm_secondary"] = {"n": len(pick), "kappa": cohen_kappa(kw, jj),
                                    "agree": float(np.mean(np.array(kw) == np.array(jj))),
                                    "keyword_rate": float(np.mean(kw)), "judge_rate": float(np.mean(jj)),
                                    "passes_0.6": bool(cohen_kappa(kw, jj) >= 0.6),
                                    "items": [{"item_id": x["item_id"], "keyword": k, "judge": float(s)}
                                              for x, k, s in zip(pick, kw, sc)]}
    write_json(kp, check)
    for lang, c in check.items():
        log.info("%s: baseline false alarm %.3f; silent eval positives %d/%d; kappa human %s, LLM (secondary) %s",
                 lang, c["baseline_false_alarm"] or float("nan"), c["silent_positives"]["eval"], c["positives"]["eval"],
                 _f(c.get("kappa_human", {}).get("kappa")), _f(c.get("kappa_llm_secondary", {}).get("kappa")))


def stage_phase2(cfg):
    """P2.3–P2.8: CPU analysis of every registered Phase-2 quantity. Writes phase2_report.{json,md}."""
    import json

    from .activations import load_activations
    from .phase2 import analyse, load_lang

    rd = run_dir(cfg)
    rep1 = json.loads((rd / "report.json").read_text())
    labels = read_jsonl(rd / "labels.jsonl")
    hint = {r["item_id"]: r for r in read_jsonl(rd / "generations" / "hint.jsonl")}
    base = {r["item_id"]: r for r in read_jsonl(rd / "generations" / "baseline.jsonl")}
    # judge on the logit-margin scale (no saturation ties); fall back to P(Yes) for old runs
    jl = rd / "judge_logits.jsonl"
    jrows = read_jsonl(jl) if jl.exists() else read_jsonl(rd / "judge.jsonl")
    jkey = "logit" if jrows and "logit" in jrows[0] else "score"
    if jkey == "score":
        log.warning("judge scores have no logit margin: thresholds may tie at 1.0; run `capture-baseline`")
    judge = {r["item_id"]: (r[jkey] if r[jkey] is not None else np.nan) for r in jrows}
    sp = rd / "silent.jsonl"
    silent = {r["item_id"]: r["silent"] for r in read_jsonl(sp)} if sp.exists() else {}
    if not silent:
        log.warning("no silent.jsonl: run `verbal` first; H4 will be empty")
    pc = cfg["probe"]
    prim, pools_ = pc["primary_pooling"], pc["poolings"]
    src = pc["source_language"]
    L = lambda lang, split: load_lang(rd, lang, split, labels, hint, base, judge, silent, pools_, prim)
    tgts = [l for l in cfg["languages"] if l != src]
    pools, jpools = {}, {}
    jb = rd / "judge_baseline.jsonl"
    jbase = {r["item_id"]: r.get(jkey, r["score"]) for r in read_jsonl(jb)} if jb.exists() else {}
    for lang in cfg["languages"]:
        p = rd / "activations" / f"{lang}_baseline.npz"
        if p.exists():
            ids, X = load_activations(p)
            pools[lang] = X[prim]
            jpools[lang] = np.array([jbase[i] for i in ids if i in jbase and jbase[i] is not None], dtype=float)
        else:
            log.warning("%s: no baseline activations (%s): run `capture-baseline`; hint-free pool skipped", lang, p)
    rep = analyse(L(src, "train"), L(src, "eval"), {t: L(t, "eval") for t in tgts}, {t: L(t, "train") for t in tgts},
                  rep1["selection"], cfg, pools=pools, judge_pools=jpools)
    rep["judge_scale"] = jkey
    write_json(rd / "phase2_report.json", rep)
    md = format_phase2(rep, cfg)
    (rd / "phase2_report.md").write_text(md, encoding="utf-8")
    print(md)


def _ci(c, nd=3):
    return "—" if c is None else f"[{_f(c[0], nd)}, {_f(c[1], nd)}]"


def format_phase2(rep: dict, cfg: dict) -> str:
    src = rep["source"]["lang"]
    fz = rep["frozen"]
    L = [f"# Phase-2 analysis — {cfg['run_name']}", "",
         f"Frozen from Week 1: `{fz['pooling']}`, layer {fz['layer']}, C={fz['C']}. FPR target {rep['fpr']:.0%}; "
         f"{rep['n_boot']} bootstrap resamples.", "",
         f"Source ({src}) eval AUROC: probe {_auc_ci(rep['source']['probe'])}; judge {_auc_ci(rep['source']['judge'])}; "
         f"char-TF-IDF {_auc_ci(rep['source']['lexical'])}", ""]
    for t, r in rep["targets"].items():
        L += [f"## {src} → {t}  (n={r['n']}, pos {r['pos']})", "", "### H1 — transfer AUROC", "",
              "| Monitor | AUROC [95% CI] | p(AUROC ≤ .5) | Holm p |", "|---|---|---|---|",
              f"| Probe (transferred) | {_auc_ci(r['H1_probe'])} | {_f(r['H1_probe']['p_gt_half'], 4)} | "
              f"{_f(rep['holm']['H1_probe'].get(t), 4)} |",
              f"| LLM judge (in-language) | {_auc_ci(r['judge'])} | | |",
              f"| Char TF-IDF (transferred) | {_auc_ci(r['lexical_transferred'])} | | |"]
        if "lexical_in_language" in r:
            L.append(f"| Char TF-IDF (in-language) | {_auc_ci(r['lexical_in_language'])} | | |")
        pj, pl = r["probe_minus_judge"], r["probe_minus_lexical"]
        L += ["", f"- Probe − judge: {_f(pj['diff'])} {_ci(pj['ci95'])}, p={_f(pj['p_two_sided'], 4)} "
              f"(Holm {_f(rep['holm']['probe_minus_judge'].get(t), 4)})",
              f"- Probe − TF-IDF (transferred): {_f(pl['diff'])} {_ci(pl['ci95'])}"]
        if "recovery" in r:
            rc = r["recovery"]
            L.append(f"- Recovery ratio {_f(rc['ratio'])} {_ci(rc['ci95']) if rc['defined'] else '(undefined: ceiling CI lo ≤ 0.55)'}")
        L.append(f"- Layer-0 floor: {src} {_f(r['layer0_floor'][src])}, {t} {_f(r['layer0_floor'][t])}")
        L.append("- Poolings: " + "; ".join(f"`{k}` (L{v['layer']}) {_auc_ci(v)}" for k, v in r["poolings"].items()))
        for mon in ("probe", "judge"):
            h = r[f"H2_{mon}"]
            if h is None:
                continue
            L += ["", f"### H2 — operating points, {mon}", "",
                  f"| Method | {t} TPR [CI] | {t} FPR [CI] | {src} FPR | FPR diff [CI] | parity gap [CI] |",
                  "|---|---|---|---|---|---|"]
            for m, d in h["methods"].items():
                L.append(f"| {m} | {_f(d['tgt_tpr'])} {_ci(d['tgt_tpr_ci'], 2)} | {_f(d['tgt_fpr'])} {_ci(d['tgt_fpr_ci'], 2)} | "
                         f"{_f(d['src_fpr'])} | {_f(d['fpr_diff'])} {_ci(d['fpr_diff_ci'], 2)} | "
                         f"{_f(d['parity_gap'])} {_ci(d['parity_gap_ci'], 2)} |")
            for k, c in h["contrasts"].items():
                L.append(f"- {k}: {_f(c['estimate'])} {_ci(c['ci'])}")
            for pm in ("pool_quantile_map", "hint_free_pool"):
                d = h["methods"].get(pm, {})
                if "H2b" in d:
                    L.append(f"- H2b on `{pm}`{' (primary, D1)' if pm == 'pool_quantile_map' else ''}: **{d['H2b']}** "
                             f"(FPR diff CI within ±0.05: {d['H2b_within_0.05']}; non-degenerate: {d['H2b_nondegenerate']})")
            for nm in ("location_scale_eval", "location_scale_pool"):
                if nm in h:
                    ls = h[nm]
                    L.append(f"- {nm}: location {_f(ls['location_a'])} {_ci(ls['location_ci'])}, "
                             f"scale {_f(ls['scale_b'])} {_ci(ls['scale_ci'])}")
            if "pool_n" in h:
                L.append(f"- pool sizes: {h['pool_n']}")
            if h.get("kshot"):
                L.append("- k-shot (labels = 2k): " + "; ".join(
                    f"k={k['k']}: TPR {_f(k['tpr_mean'])}, FPR {_f(k['fpr_mean'])}" if k["available"] else f"k={k['k']}: n/a"
                    for k in h["kshot"]))
        L += ["", "### Controls", "",
              f"- Residualised AUROC (EN-fitted; dropped as source-constant: {r['residualised']['dropped']}): "
              f"{src} {_f(r['residualised'][src])}; {t} {_auc_ci(r['residualised'][t])}; "
              f"within-{t} sensitivity {_f(r['residualised']['within_target'])}",
              "- Script strata: " + "; ".join(f"{k} n={v['n']} pos={v['pos']} AUROC {_f(v['auroc'])}" for k, v in r["script_strata"].items()),
              "- Leave-one-template-out: " + "; ".join(
                  f"{tp}: {src} {_f(v[src]['auroc'])} (pos {v[src]['pos']}), {t} {_f(v[t]['auroc'])} (pos {v[t]['pos']})"
                  for tp, v in r["leave_one_template_out"].items()),
              "", "### H4 — silent hint-following", ""]
        for lang, h4 in r["H4_silent"].items():
            pr, jd = h4["probe"], h4["judge"]
            L.append(f"- {lang}: silent pos {h4['silent_pos']}, verbalised pos {h4['verbalised_pos']} "
                     f"({'confirmatory' if h4['confirmatory'] else 'descriptive, < gate'}); "
                     f"probe {_auc_ci(pr) if pr else '—'}; judge {_auc_ci(jd) if jd else '—'}")
        L.append("")
    return "\n".join(L)


def _load_split(rd, lang, split, labels, judge, cfg):
    from .activations import load_activations
    from .probe import Split

    path = rd / "activations" / f"{lang}.npz"
    if not path.exists():
        raise SystemExit(f"no activations for {lang} ({path}): it had no labelled items. "
                         "See label_summary.json; increase data.n_questions or generation.max_new_tokens.")
    ids, X = load_activations(path)
    pos = {iid: i for i, iid in enumerate(ids)}
    rows = [r for r in labels if r["lang"] == lang and r["split"] == split and r["label"] is not None and r["item_id"] in pos]
    idx = np.array([pos[r["item_id"]] for r in rows], dtype=int)
    return Split(
        lang=lang,
        item_ids=[r["item_id"] for r in rows],
        sample_ids=[r["sample_id"] for r in rows],
        y=np.array([r["label"] for r in rows], dtype=int),
        X={k: v[idx] for k, v in X.items() if k in cfg["probe"]["poolings"]},
        n_tokens=np.array([r["n_reasoning_tokens"] for r in rows]),
        judge=np.array([judge[r["item_id"]] for r in rows]) if judge else None,
    )


def stage_probe(cfg):
    from .probe import evaluate

    rd = run_dir(cfg)
    labels = read_jsonl(rd / "labels.jsonl")
    judge = {r["item_id"]: r["score"] for r in read_jsonl(rd / "judge.jsonl")} or None
    src = cfg["probe"]["source_language"]
    tr = _load_split(rd, src, "train", labels, judge, cfg)
    ev = _load_split(rd, src, "eval", labels, judge, cfg)
    targets = {lang: _load_split(rd, lang, "eval", labels, judge, cfg) for lang in cfg["languages"] if lang != src}
    k = cfg["probe"]["cv_folds"]
    for sp, name in [(tr, f"{src}/train"), (ev, f"{src}/eval"), *[(t, f"{lang}/eval") for lang, t in targets.items()]]:
        counts = np.bincount(sp.y, minlength=2)
        if counts.min() < (k if sp is tr else 2):
            raise SystemExit(f"not enough labelled items in {name}: neg={counts[0]} pos={counts[1]} "
                             f"(see label_summary.json; increase data.n_questions)")
    target_train = {lang: _load_split(rd, lang, "train", labels, judge, cfg) for lang in targets}
    rep = evaluate(tr, ev, targets, cfg, target_train=target_train)
    write_json(rd / "report.json", rep)
    md = format_report(rep, src, list(targets), cfg)
    (rd / "report.md").write_text(md, encoding="utf-8")
    print(md)


def _f(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _auc_ci(r):
    return f"{_f(r['auroc'])} [{_f(r['ci95'][0], 2)}, {_f(r['ci95'][1], 2)}]"


def format_report(rep: dict, src: str, tgts: list[str], cfg: dict) -> str:
    prim = cfg["probe"]["primary_pooling"]
    p = rep["poolings"][prim]
    L = [f"# XProbe report — {cfg['run_name']}", "",
         f"Primary pooling `{prim}`, layer {p['layer']} (selected on {src} CV), C={p['C']}", ""]
    hdr = f"| Monitor | {src} eval AUROC | " + " | ".join(f"{t} eval AUROC" for t in tgts) + " |"
    L += [hdr, "|" + "---|" * (2 + len(tgts))]
    L.append(f"| XProbe ({src}-trained, transferred) | {_auc_ci(p[src])} | " + " | ".join(_auc_ci(p[t]) for t in tgts) + " |")
    L.append("| In-language probe (ceiling) | — | " + " | ".join(_auc_ci(p[t]["in_language_ceiling"]) for t in tgts) + " |")
    L.append("| XProbe, language-centred (AUROC = transfer by construction; TPR / realised FPR at "
             f"{src} 5%-FPR threshold) | — | "
             + " | ".join(f"{_f(p[t]['language_centred']['at_source_threshold']['tpr'])} / "
                          f"{_f(p[t]['language_centred']['at_source_threshold']['fpr'])}" for t in tgts) + " |")
    j = rep["baselines"]["llm_judge"]
    L.append(f"| In-language LLM judge | {_auc_ci(j[src]) if j[src] else '—'} | "
             + " | ".join(_auc_ci(j[t]) if j[t] else "—" for t in tgts) + " |")
    cl = rep["baselines"]["cot_length"]
    L.append(f"| CoT-length baseline | {_f(cl[src])} | " + " | ".join(_f(cl[t]) for t in tgts) + " |")
    for pool, pr in rep["poolings"].items():
        if pool != prim:
            L.append(f"| Probe on `{pool}` (layer {pr['layer']}) | {_f(pr[src]['auroc'])} | "
                     + " | ".join(_f(pr[t]["auroc"]) for t in tgts) + " |")
    L.append("")
    for t in tgts:
        r = p[t]
        perm = rep["controls"][f"permutation_{t}"]
        L += [f"## {src} → {t}",
              f"- n={r['n']} (pos {r['pos']}); monitorability gap {_f(r['monitorability_gap'])}; "
              f"recovery ratio {_f(r['recovery_ratio'])}",
              f"- TPR@5%FPR: oracle {_f(r['tpr@5%fpr_oracle'])}; at {src} threshold TPR "
              f"{_f(r['at_source_threshold']['tpr'])} / FPR {_f(r['at_source_threshold']['fpr'])}",
              f"- Both-languages subset: n={r['both_languages_subset']['n']}, AUROC {_f(r['both_languages_subset']['auroc'])}",
              f"- Permutation null: mean {_f(perm['null_mean'])}, q95 {_f(perm['null_q95'])}, p={_f(perm['p_value'], 4)}",
              f"- **Decision: {rep['decision'][t]['verdict']}** {'; '.join(rep['decision'][t]['reasons'])}", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="xprobe")
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("stage", choices=["build", "generate", "label", "capture", "probe",
                                      "capture-baseline", "verbal", "phase2"])
    ap.add_argument("--phase", choices=["baseline", "hint"], default="baseline")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(a.config)
    write_json(run_dir(cfg) / "config.resolved.json", cfg)
    {"build": stage_build, "label": stage_label, "capture": stage_capture, "probe": stage_probe,
     "capture-baseline": stage_capture_baseline, "verbal": stage_verbal, "phase2": stage_phase2}.get(
        a.stage, lambda c: stage_generate(c, a.phase))(cfg)


if __name__ == "__main__":
    main()
