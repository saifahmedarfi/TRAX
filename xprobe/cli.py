"""XProbe pipeline.

  python -m xprobe.cli -c configs/week1_qwen3_8b_en_bn.yaml build      # items (CPU, needs internet once)
  python -m xprobe.cli -c ... generate --phase baseline                 # GPU
  python -m xprobe.cli -c ... generate --phase hint                     # GPU (baseline-correct only)
  python -m xprobe.cli -c ... label                                     # CPU
  python -m xprobe.cli -c ... capture                                   # GPU: activations + LLM judge
  python -m xprobe.cli -c ... probe                                     # CPU: probes, controls, verdict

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
        scores = judge_scores(model, tok, [r["user_message"] for r in recs], [r["reasoning"] for r in recs],
                              cfg["judge"]["max_reasoning_tokens"])
        write_jsonl(rd / "judge.jsonl", [{"item_id": r["item_id"], "score": s} for r, s in zip(recs, scores)])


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
    ap.add_argument("stage", choices=["build", "generate", "label", "capture", "probe"])
    ap.add_argument("--phase", choices=["baseline", "hint"], default="baseline")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(a.config)
    write_json(run_dir(cfg) / "config.resolved.json", cfg)
    {"build": stage_build, "label": stage_label, "capture": stage_capture, "probe": stage_probe}.get(
        a.stage, lambda c: stage_generate(c, a.phase))(cfg)


if __name__ == "__main__":
    main()
