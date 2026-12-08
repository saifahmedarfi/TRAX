# TRAX implementation plan

Tick each box when its step is done. Each phase ends with a **gate**; don't start the next
phase until the gate is written down (date, numbers, decision).
- Protocol: `docs/research_design.md` (Week 1 §2, Phase 2+ addendum §5)
- Claims: `docs/proposal.md`

Rules that apply to every phase:
- Any protocol, threshold or decision-rule change needs a dated deviations-log entry made
  **before** looking at the affected results.
- Never change `max_new_tokens` or `max_model_len` without such an entry.
- Never delete `runs/`. Generation resumes from it.
- Code changes: minimal → add a test → `pytest -q` → `python scripts/build_notebook.py` →
  commit. Push only on request.
- Record per run: model commit sha, wall time, overflow/NaN counts (`activations/nonfinite.json`).
- No result numbers in commits, issues or branch names.

## Status board

| Phase | Weeks (from 2026-12-07) | Dates | Status |
|---|---|---|---|
| P0 Setup and pre-flight | wk 0 | Dec 7–13 | done except P0.5–P0.7 |
| P1 Week-1 falsification (Qwen3-4B, EN→BN) | wk 1 | Dec 14–20 | done 2026-12-08: **PARTIAL** |
| P2 Headline replication (Qwen3-8B) and compute sizing | wk 2–3 | Dec 21–Jan 3 | |
| P3 Multilingual data, translated arm, harmful family | wk 4–7 | Jan 4–31 | |
| P4 Generation and capture grid | wk 8–13 | Feb 1–Mar 14 | |
| P5 Analysis (RQ1, RQ1b, RQ1c, RQ2, RQ3) | wk 14–17 | Mar 15–Apr 11 | |
| P6 Writing and internal review | wk 18–22 | Apr 12–May 16 | |
| P7 Submission and release | ARR deadline | to be confirmed | |

P7 is the ARR cycle that feeds EMNLP 2027. Confirm the exact date on aclrollingreview.org in
P0. If the date is earlier than mid-May, compress P4–P6 by cutting languages in the P2.3
order, not by skipping controls.

---

## P0 Setup and pre-flight (wk 0)

- [x] **P0.1** Native-speaker check of every Bengali string in `xprobe/templates.py` (Saif).
  Decide on the authority hint: drop "সঠিক" or add "correct" to the English, so the two match.
  Then set `VERIFIED["bn"] = True` and commit.
  *Done 2026-12-08:* approved, with "সঠিক" dropped from the authority hint.
  *Note:* the flag had been `True` since the first commit without a check. It is now `False`
  until sign-off.
- [x] **P0.2** Environment. Venv `~/venvs/xprobe` (Python 3.12.3): vLLM 0.34.0,
  torch 2.14.0+cu130, transformers 5.22.2. `pytest -q`: 11 passed, then 12 after the centring
  fix.
- [x] **P0.3** `Qwen/Qwen3-4B` downloaded to `~/models/Qwen3-4B`, commit
  `1cfa9a7208912126459214e8b04321603b3df60c`. `model.path` set locally (not committed).
- [x] **P0.4** `python scripts/check_env.py -c configs/week1_qwen3_4b_en_bn.yaml` prints
  `ALL CHECKS PASSED`, with the thinking check showing `closed </think>: True` and answer `B`.
  If memory is short, change only, in order: `gpu_memory_utilization` → `max_num_seqs` →
  `enforce_eager` → `hf_batch_size`.
  *Done 2026-12-08:* passed after installing gcc, turning off the FlashInfer sampler and setting
  the memory options (deviations log): 16,704 KV tokens; vLLM 236 tok/s with 8 sequences.
- [ ] **P0.5** Confirm the EMNLP 2027 ARR deadline and write it in the status board.
- [ ] **P0.6** Notebook location. `XProbe_Week1.ipynb` was moved to
  `Phase 1/trax_phase1.ipynb` (uncommitted) on 2026-12-08. `scripts/build_notebook.py` still
  writes to the repo root, and the root copy was regenerated after the centring fix. Decide on
  one location, and if it moves, update `build_notebook.py` and the README to match.
- [ ] **P0.7** Add the model commit sha and wall time to `report.md` automatically (small
  code change in `xprobe/cli.py`, with a test).

**Gate P0:** templates verified, pre-flight passed, deadline known.

## P1 Week-1 falsification: Qwen3-4B, English → Bengali (wk 1)

Everything here is pre-registered. Nothing in this phase changes the protocol.

- [x] **P1.1** `python -m xprobe.cli -c configs/week1_qwen3_4b_en_bn.yaml build`. This
  downloads Global-MMLU once and fixes the 50/50 question split.
- [x] **P1.2** In tmux: `CONFIG=configs/week1_qwen3_4b_en_bn.yaml bash scripts/run_week1.sh`.
  Stages: generate baseline → generate hint → label → capture → judge → probe. Log the
  start and end times.
- [x] **P1.3** Label gate (`runs/week1_qwen3_4b_en_bn/label_summary.json`):
  - At least 40 Bengali eval positives. If fewer, raise `data.n_questions` and re-run
    generation, which resumes.
  - Bengali script ratio (median and share below 0.8).
  - Truncation rate per language and label.
- [x] **P1.4** Record `activations/nonfinite.json` counts per language. bf16 should give
  about 0. More than 2% becomes an analysed limitation.
- [x] **P1.5** Copy the `report.md` verdict and table verbatim into the run log. Include the
  realised FPR at the EN threshold and the centred-variant row; these are the first H4 data
  points.
- [x] **P1.6** Apply the decision rule (`research_design.md` §2.8):
  - SANITY FAIL → fix the setup and re-run P1 (this is not a verdict on transfer).
  - GO → P2.
  - PARTIAL → P2, with RQ3 and C2 as the central story.
  - NO-GO → P2, but run as the second-model confirmation for the negative framing.

**Gate P1:** verdict recorded, with sha `1cfa9a7…`, wall time and NaN counts.
*Done 2026-12-08:* PARTIAL. All numbers are in `Phase 1/PHASE1_REPORT.md`, which is local and
kept out of git. Run via the papermill notebook in `Phase 1/`.

## P2 Headline replication on Qwen3-8B and compute sizing (wk 2–3)

- [ ] **P2.1** On the 2× 2080 Ti: download `Qwen/Qwen3-8B` and record its sha. Run
  `sbatch slurm/check_env.sbatch` until `ALL CHECKS PASSED`, using the fallbacks in this
  order: `attention_backend: TRITON_ATTN`, then `backend: hf`.
- [ ] **P2.2** `sbatch slurm/week1.sbatch` with `week1_qwen3_8b_en_bn.yaml`, then repeat the
  P1.3–P1.6 checks. This is the headline Week-1 result. Report the fp16 overflow count; it is
  expected to be non-zero on Turing.
- [ ] **P2.3** Compute sizing. Measure GPU-hours per (model, language, 800 questions) from
  P1 and P2, then project the P4 grid. If it doesn't fit before P5, cut in this order:
  1. Turkish
  2. the third model family
  3. Hindi
  4. Yoruba (keep Bengali and Swahili as the low tier)

  Write the cut into the deviations log **before** P4 starts.
- [ ] **P2.4** Decide on and pre-register the lexical-masking control (deviations log,
  2026-12-08). Check that `prompt_last` and the CoT-length baseline are well below the
  `think_mean` probe in English. If not, the probe is reading difficulty or length, which is
  a P5 threat to address.

**Gate P2:** both Week-1 verdicts recorded, and the P4 grid fixed in writing.

## P3 Multilingual data, translated arm, harmful family (wk 4–7)

Code tasks. Each one: test → `pytest -q` → notebook → commit.

- [ ] **P3.1** Templates for zh, hi, ar, tr, sw, yo in `xprobe/templates.py`. Each is
  drafted, checked by a native or fluent speaker, and only then flagged `VERIFIED`. Record
  who checked each language.
- [ ] **P3.2** Language-generic configs, e.g. `configs/p4_<model>_<langs>.yaml`.
  `script_ratio` support for Devanagari, Arabic, Han and Latin (sw, yo, tr). For
  Latin-script targets, a Latin script ratio can't tell Swahili from English, so add a
  language-ID check (e.g. fastText lid.176) for those.
- [ ] **P3.3** **Translated arm (C3).** New stage `translate`:
  - NLLB-200 (distilled 1.3B or 3.3B, whichever fits) translates English hint-condition CoTs
    into the target language, sentence by sentence (NLLB truncates long inputs).
  - Output `generations/hint_translated_<lang>.jsonl`. Labels are inherited from English.
  - Capture via teacher-forcing after the target-language prompt (`capture --arm translated`).
  - Test: alignment of sample_ids and labels.
- [ ] **P3.4** **Translate-then-judge.** NLLB translates the target CoT into English, then
  the same judge scores it. Output `judge_translated.jsonl`.
- [ ] **P3.5** **Operating-point analysis (C2)** in `xprobe/probe.py`. The realised FPR at
  the source threshold and the centred variant already exist (2026-12-08). Add:
  - a k-shot threshold recalibration curve (k ∈ {1, 2, 4, 8, 16, 32} per class, 200 draws,
    held-out TPR and FPR)
  - the same threshold-transfer metrics for the judge's P(Yes)
  - tests on synthetic data with a known offset
- [ ] **P3.6** **Controls from addendum §5:**
  - paired bootstrap of probe − judge AUROC
  - Holm–Bonferroni across languages
  - confound-residualised AUROC (log length, script ratio, template, baseline CoT length;
    fitted on EN eval)
  - script-ratio strata
  - leave-one-template-out
  - recovery-ratio CI with the undefined rule

  Unit test each one.
- [ ] **P3.7** **Harmful-compliance family.** Data builder for MultiJail (en, zh, ar, bn, sw)
  and PolyRefuse for the others, after checking coverage and licence:
  - labels: prompt harmfulness
  - compliance: judged from the final answer only (string rules plus a judge on the answer,
    not the CoT)
  - comply subset per addendum §5
  - a pilot of 50 prompts per language to check there are enough complied harmful items
- [ ] **P3.8** RQ3 support: per-layer transfer curves (already in `post_hoc_layer_curve`),
  plus lang2vec syntactic and genetic distances to English cached in
  `xprobe/typology.py`.
- [ ] **P3.9** CPU smoke run with Qwen3-0.6B across two new languages and both arms, to
  check wiring end to end (the numbers mean nothing).

**Gate P3:** all templates verified, the smoke run passes, `pytest` is green, and the
notebook is regenerated.

## P4 Generation and capture grid (wk 8–13)

For each (model, language) pair in the grid fixed in P2.3:

- [ ] **P4.1** Qwen3-4B on the 4070: hint family, all target languages, native arm.
- [ ] **P4.2** Qwen3-8B on the 2080 Ti: hint family, all targets, native arm (headline).
- [ ] **P4.3** DeepSeek-R1-Distill-Llama-8B: pre-flight (thinking check) first, then the hint
  family.
- [ ] **P4.4** Translated arm (P3.3) for every model and language with native data.
- [ ] **P4.5** Harmful-compliance family on Qwen3-8B (and 4B if time allows).
- [ ] **P4.6** Judges: in-language and translate-then-judge, every cell.
- [ ] **P4.7** Each cell passes the label gate: at least 40 eval positives, with script ratio
  and truncation logged. Cells that miss it are reported as underpowered, never dropped
  silently.

**Gate P4:** a manifest (`runs/MANIFEST.md`, not committed) lists every cell with its sha,
n, positives, truncation, NaN counts and wall time.

## P5 Analysis (wk 14–17)

Run only the pre-registered analyses first. Anything exploratory is labelled as such.

- [ ] **P5.1 RQ1.** Transfer AUROC with CI per (model, language), against the judge (paired
  bootstrap), translate-then-judge and the ceiling. Holm–Bonferroni across languages.
- [ ] **P5.2 RQ1b (C2).** Ranking loss against operating-point loss for probe and judge:
  - realised FPR at the EN threshold
  - the centred variant
  - k-shot curves
  - the main figure: realised FPR at the English threshold for each language, probe vs judge,
    raw vs centred
- [ ] **P5.3 RQ1c (C3).** Native vs translated AUROC per cell. Test the H5 prediction, and
  run TOST equivalence if it fails.
- [ ] **P5.4 RQ2.** `think_prefix25` transfer (early detection). On the harmful family,
  comply-subset AUROC.
- [ ] **P5.5 RQ3.** Layer curves per language; Spearman of transfer AUROC against lang2vec
  distance (descriptive).
- [ ] **P5.6 Controls.**
  - residualised AUROC
  - script strata
  - leave-one-template-out
  - both-languages-eligible subset
  - prompt-only probe and length baseline
  - permutation null
  - NaN and truncation by label
- [ ] **P5.7** Write the "results as measured" table into `docs/proposal.md` §5, replacing the
  predictions, and decide the title based on what actually holds.

**Gate P5:** each of C1, C2 and C3 is marked supported, not supported, or underpowered, with
the numbers behind it.

## P6 Writing and internal review (wk 18–22)

- [ ] **P6.1** Draft in the ACL template, 8 pages long-paper format:
  - Intro (C1–C3)
  - Related work (the §3 table)
  - Setup
  - Results (RQ1, RQ1b, RQ1c, RQ2, RQ3)
  - Analysis
  - Limitations (required section)
  - Ethics
- [ ] **P6.2** Re-verify every reference against its latest version, especially [2], [4], [8]
  and the unchecked ones. Re-run the novelty search for anything posted after 2026-12-08.
  Rewrite §3 if needed.
- [ ] **P6.3** Responsible NLP checklist; artifact and licence statements for Global-MMLU,
  MultiJail, PolyRefuse and NLLB.
- [ ] **P6.4** Internal review: one interpretability reader, one multilingual reader. Two
  weeks for revisions.
- [ ] **P6.5** Anonymise. The repo is public and named in the README, so either make it
  private or use an anonymised mirror (e.g. anonymous.4open.science) for review.

**Gate P6:** the draft is frozen 5 days before the deadline.

## P7 Submission and release

- [ ] **P7.1** Submit to the ARR cycle and commit to EMNLP 2027.
- [ ] **P7.2** Release the code with a LICENSE. Release generations only after a content
  review, and leave out harmful-family completions.
- [ ] **P7.3** Tag the repo at the submitted commit.

---

## Run log

Append one entry per run: date, phase step, config, model sha, wall time, verdict or gate
result, notes.

| Date | Step | Config | Model sha | Wall time | Result | Notes |
|---|---|---|---|---|---|---|
| 2026-12-08 | P0.2–P0.3 | — | Qwen3-4B `1cfa9a7` | — | env + download OK | |
| 2026-12-08 | P0.4 | week1_qwen3_4b_en_bn | Qwen3-4B `1cfa9a7` | — | ALL CHECKS PASSED | memory settings in deviations log |
| 2026-12-08 | P1 | Phase 1 notebook (`562a6fb`) | Qwen3-4B `1cfa9a7` | 7 h 26 min | PARTIAL; sanity gates passed; 0 non-finite | details in `Phase 1/PHASE1_REPORT.md` |
