# TRAX implementation plan (v2, 2026-12-08)

The plan for `docs/proposal.md` v3 (claims C1–C4). The protocol and every pre-registered test are
in `docs/research_design.md`.

How to use it:
- Tick a box when its **Done when** line is true.
- Each phase ends with a **gate**. Write the gate result in the run log (§9) before starting the
  next phase.
- Step IDs (`P2.3`) are stable. Cite them in commit messages and notes.

Columns used in every phase table:
- **Who:** S = Saif; C = Claude (or any coding assistant); S+C = Claude prepares, Saif checks.
- **Est.:** working time, excluding unattended GPU time, which is listed separately.

## 0. Rules that apply to every step

1. **Pre-registration first.** Any new test, threshold or protocol change gets a dated entry in
   `docs/research_design.md` *before* the data it applies to exists or is looked at.
2. **Development vs confirmatory.** Qwen3-4B EN→BN (Week 1) is the development set, so method
   tuning happens only there. Every other cell is confirmatory.
3. **Never change** `max_new_tokens` (6144) or `max_model_len` (8192) without a deviations entry.
   For memory, only these may change, in order: `gpu_memory_utilization` / `kv_cache_memory_gib`
   → `max_num_seqs` → `enforce_eager` → `hf_batch_size`.
4. **Never delete `runs/`.** Generation resumes from it.
5. **Code changes:** minimal change → unit test → `pytest -q` → `python scripts/build_notebook.py`
   → commit with the step ID. Push only when Saif asks.
6. **Privacy:** no result numbers in commits, issues, branch names or public docs. Numbers live in
   `Phase N/` folders, which are git-ignored.
7. **Per run, record:** model commit sha, repo commit, wall time, NaN/overflow counts, truncation
   per language and label.

## 1. Status board

| Phase | Goal | Dates (planned) | Gate | Status |
|---|---|---|---|---|
| P0 | Setup and pre-flight | Dec 7–8 | env, templates, pre-flight | ✅ done (P0.5–P0.7 open) |
| P1 | Week-1 falsification, Qwen3-4B EN→BN | Dec 8 | pre-registered verdict | ✅ **PARTIAL** |
| P2 | Register and build C2/C4 tooling; 8B headline replication | Dec 9 – Jan 3 | 8B verdict, tooling tested, grid fixed | 🟡 started 2026-12-08 (P2.1–P2.8 done; D1–D2 registered; D3 open) |
| P3 | Languages, translated arm, baselines, harmful family | Jan 4 – Jan 31 | smoke run passes, all templates verified | ⬜ |
| P4 | Generation and capture grid | Feb 1 – Mar 21 | manifest complete | ⬜ |
| P5 | Confirmatory analysis H1–H4, RQ5 | Mar 22 – Apr 18 | each claim marked supported / not / underpowered | ⬜ |
| P6 | Writing, verification, internal review | Apr 19 – May 21 | draft frozen | ⬜ |
| P7 | Submission and release | ARR deadline (tentative 28 May 2027) | submitted | ⬜ |

Critical path: P2.1 → P2.6 (8B run) → P2.9 (grid) → P4 → P5 → P6.
P3 code work runs in parallel with the P2.6 GPU time.

---

## P0 Setup and pre-flight (done)

| ID | Step | Who | Done when | Status |
|---|---|---|---|---|
| P0.1 | Native-speaker check of the Bengali strings; flag set | S | `VERIFIED["bn"] = True` committed | ✅ "সঠিক" dropped from the authority hint |
| P0.2 | Venv `~/venvs/xprobe` (vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.22.2), gcc, papermill, Jupyter | C | `pytest -q` green | ✅ 15 passed |
| P0.3 | `Qwen/Qwen3-4B` downloaded | C | sha recorded | ✅ `1cfa9a7208912126459214e8b04321603b3df60c` |
| P0.4 | Pre-flight on the 4070 | C | `ALL CHECKS PASSED` | ✅ after memory and sampler settings (deviations log) |
| P0.5 | Confirm the EMNLP 2027 ARR deadline | S | official date in §1 | ⬜ tentative 28 May 2027 (third-party tracker) |
| P0.6 | One notebook location | S | decision recorded | ⬜ root copy is generated; the `Phase 1/` copy is the run record |
| P0.7 | Model sha and wall time written into `report.md` automatically | C | test passes | ⬜ |
| P0.8 | GitHub auth on `seal4070`, then push | S | `git push origin main` works | ⬜ see §10 |

## P1 Week 1: Qwen3-4B EN→BN (done)

| ID | Step | Done when | Status |
|---|---|---|---|
| P1.1 | `build` (Global-MMLU, CS dropped, N = 800, split fixed) | `items.jsonl` 1600 rows | ✅ |
| P1.2 | Notebook run via papermill (`Phase 1/`) | `PAPERMILL_EXIT 0` | ✅ 7 h 26 min |
| P1.3 | Label gate: ≥ 40 BN eval positives; script share; truncation | values in the run report | ✅ |
| P1.4 | NaN/overflow counts | `nonfinite.json` read | ✅ 0 / 0 |
| P1.5 | `report.md` verdict copied verbatim | `Phase 1/PHASE1_REPORT.md` | ✅ |
| P1.6 | Apply the rule → next action | verdict logged | ✅ PARTIAL → proceed; C2 and RQ5 central |

**Gate P1:** passed on 2026-12-08. Numbers are in `Phase 1/PHASE1_REPORT.md` (private).

---

## P2 Register and build the C2/C4 tooling; 8B headline replication (Dec 9 – Jan 3)

Everything new is registered **before** the 8B run, so the 8B run is the first confirmatory test
of H2 (C2).

| ID | Step | Who | How / where | Output | Done when | Est. |
|---|---|---|---|---|---|---|
| P2.1 | **Register** H1–H4 tests, the hint-free pool, parity metric, lexical baseline, silent subset and power gate | S+C | `research_design.md` dated entry | entry committed | committed before any 8B generation | ✅ approved 2026-12-08 |
| P2.2 | Capture activations for **baseline (no-hint) CoTs** of eval questions, all poolings | C | `xprobe.cli capture-baseline`; `activations/{lang}_baseline.npz`, `judge_baseline.jsonl` | npz files | smoke run | ✅ code 2026-12-08 |
| P2.3 | Thresholding module: raw, centring, standardisation, **hint-free pool**, k-shot curve (k ∈ {1, 2, 4, 8, 16, 32}, 200 draws); calibration parity gap with bootstrap CI; location/scale fit | C | `xprobe/calibrate.py`, called from `xprobe.cli phase2`; results in `phase2_report.json` | report section | synthetic tests with known shift and scale recover them | ✅ code 2026-12-08 |
| P2.4 | Same threshold methods for judge P(Yes) | C | `calibrate.py` reused | report section | test | ✅ code 2026-12-08 |
| P2.5 | Lexical baseline: character 1–4-gram TF-IDF logistic regression, EN-trained (transferred) and in-language | C | `xprobe/lexical.py` | report rows | test on synthetic text | ✅ code 2026-12-08 |
| P2.6 | Silent-subset tooling: per-language hint-reference keyword lists, `silent` flag per item, κ check against the LLM verbalisation judge (100 items per language) | S+C | `xprobe/verbal.py`, `xprobe.cli verbal`; Bengali list checked by Saif | `silent.jsonl`, `verbal_check.json` (subset only, never a label) | κ ≥ 0.6 on the 4B development data | 🟡 code done; Bengali list awaits Saif's check |
| P2.7 | Paired bootstrap (probe − judge, method − method), Holm, residualised AUROC, leave-one-template-out, script strata, recovery-ratio CI | C | `xprobe/stats.py` | report sections | unit tests | ✅ code 2026-12-08 |
| P2.8 | Develop and debug P2.2–P2.7 on Week-1 **4B data only**; write the 4B development report | C | `Phase 1/` re-analysis, labelled *development* | `Phase 1/DEV_ANALYSIS.md` | runs end to end | ✅ 2026-12-08; D1, D2 registered 2026-12-09; D3 (BN keyword check) open |
| P2.9 | Qwen3-8B: download (sha), `check_env.sbatch` to `ALL CHECKS PASSED` (fallbacks: `TRITON_ATTN`, then `backend: hf`) | S | 2× 2080 Ti | log | pre-flight passes | 0.5 d |
| P2.10 | **8B Week-1 run** with P2.2–P2.7 enabled: Week-1 rule (headline) plus the first confirmatory H2 tests | S | `sbatch slurm/week1.sbatch` with `week1_qwen3_8b_en_bn.yaml` | `Phase 2/` run and report | verdict and H2 results logged | GPU ~1–2 days |
| P2.11 | **Compute sizing:** GPU-hours per (model, language, 800 questions) from the P1 and P2.10 logs. Fix the P4 grid. If short, cut in this order: Turkish → third family → Hindi → Yoruba | S+C | run log | grid table in §5 | deviations entry committed | 0.5 d |
| P2.12 | **Power for C4:** from the 8B silent counts, the N needed for ≥ 40 silent eval positives per cell. Raise `data.n_questions` for P4 cells if affordable, otherwise C4 is descriptive | S+C | deviations entry | N per cell | committed before P4 | 0.25 d |

**Gate P2:**
- 8B Week-1 verdict recorded (GO, PARTIAL or NO-GO; NO-GO switches to the negative framing, §8).
- H2a and H2b on 8B BN recorded.
- Tooling tests green.
- Grid and N fixed in the deviations log.

## P3 Languages, translated arm, harmful family (Jan 4 – Jan 31)

| ID | Step | Who | How / where | Done when | Est. |
|---|---|---|---|---|---|
| P3.1 | Templates for zh, hi, ar, tr, sw, yo | C drafts; native / fluent speakers verify | `xprobe/templates.py`, one `VERIFIED` flag each, verifier name in a comment | all flags True with names | 1 d + reviewer time |
| P3.2 | Script share for Devanagari, Arabic, Han; language-ID (fastText lid.176) for Latin-script sw, yo, tr | C | `xprobe/parse.py` | tests per script | 0.5 d |
| P3.3 | Silent keyword lists for each new language | C drafts, speakers check | `xprobe/verbal.py` | κ check passes on the first 50 items | 0.5 d |
| P3.4 | **Translated arm (C3):** NLLB-200 (1.3B distilled, or 3.3B if it fits) translates English hint CoTs sentence by sentence into each target; teacher-forced after the target prompt; English labels kept | C | `xprobe/translate.py`, `capture --arm translated` | sample_id/label alignment test; 50 translations per language spot-checked | 2 d |
| P3.5 | Translate-then-judge: target CoT → English with NLLB, then the judge | C | `judge --translated` | rows in the report | 0.5 d |
| P3.6 | Pooled EN+ZH probe arm | C | `probe.source_languages: [en, zh]` | test | 0.5 d |
| P3.7 | Language-generic configs per (model, languages) | C | `configs/p4_*.yaml` | load test | 0.25 d |
| P3.8 | *(If P2.11 allows)* harmful family: MultiJail en/zh/ar/bn/sw; label = prompt harmfulness; compliance from the final answer only; 50-prompt pilot per language | C | `xprobe/data_harm.py` | pilot gives enough complied-harmful items | 1.5 d |
| P3.9 | lang2vec syntactic and genetic distances to English | C | `xprobe/typology.py` (cached JSON) | values for all 7 languages | 0.25 d |
| P3.10 | CPU smoke run with Qwen3-0.6B, two new languages, both arms, every stage | C | `configs/smoke_cpu.yaml` | end to end without error | 0.5 d |

**Gate P3:** all templates verified, smoke run passes, `pytest` green, notebook regenerated.

## P4 Generation and capture grid (Feb 1 – Mar 21)

Run order: highest value first, so that a cut later loses the least.

| ID | Cell | Hardware | Done when |
|---|---|---|---|
| P4.1 | Qwen3-8B × {bn, sw, yo} native | 2080 Ti | label gate passed or marked underpowered |
| P4.2 | Qwen3-8B × {hi, ar, tr} native | 2080 Ti | as above |
| P4.3 | Qwen3-4B × all six targets (bn is done) | 4070 | as above |
| P4.4 | Translated arm for every native cell | either | captured |
| P4.5 | DeepSeek-R1-Distill-Llama-8B: pre-flight (thinking check) → bn, sw, hi first | 2080 Ti | as above |
| P4.6 | Judges: in-language and translate-then-judge, every cell | either | `judge*.jsonl` per cell |
| P4.7 | Zh training cells (for the pooled arm) per model | either | captured |
| P4.8 | *(optional)* harmful family on Qwen3-8B | 2080 Ti | captured |
| P4.9 | Manifest `runs/MANIFEST.md` (private): per cell, sha, repo commit, n, positives, silent positives, truncation, NaN, wall time | C | complete |

Label gate per cell: at least 40 eval positives. Cells below it are reported as **underpowered**,
never silently dropped.

**Gate P4:** the manifest is complete, and every cell is either analysable or marked underpowered.

## P5 Confirmatory analysis (Mar 22 – Apr 18)

Run the registered tests first. Anything else is labelled *exploratory* in the paper.

| ID | Analysis | Claim | Output |
|---|---|---|---|
| P5.1 | H1: transfer AUROC per (model, language), Holm; probe vs judge, translate-then-judge, lexical, ceiling (paired) | C1 | Table 1 |
| P5.2 | H2a–c: operating-point loss; location/scale fit; parity gap for 6 threshold methods × probe and judge; k-shot curves | C2 | Fig. 1 (parity by language), Fig. 2 (k-shot curves), Table 2 |
| P5.3 | H3: native vs translated, TOST | C3 | Table 3 |
| P5.4 | H4: silent-subset AUROC (confirmatory only if the gate is met) | C4 | Table 4 or descriptive paragraph |
| P5.5 | RQ5: layer curves by language; Spearman vs lang2vec | structure | Fig. 3 |
| P5.6 | Controls: residualised AUROC, leave-one-template-out, script strata, both-languages subset, prompt-only, length, permutation null, truncation by label | all | appendix tables |
| P5.7 | Cost: wall time per item, probe vs judge | practicality | one sentence plus a table |
| P5.8 | Decide the title and framing from §8 | — | proposal §5 updated privately |

**Gate P5:** C1–C4 each marked *supported*, *not supported* or *underpowered*, with the numbers
(private).

## P6 Writing and review (Apr 19 – May 21)

| ID | Step | Who | Done when |
|---|---|---|---|
| P6.1 | Draft in the ACL template (8 pages): intro (C1–C4); related work (proposal §3 table); setup; results by RQ; analysis; **Limitations** (required); Ethics | S+C | full draft |
| P6.2 | Re-verify every reference against its latest version, and re-run the novelty search for anything posted after 2026-12-08. Update §3 | C | all references ✔ |
| P6.3 | Responsible NLP checklist; artifact and licence statements (Global-MMLU, MultiJail, NLLB, models) | S | checklist complete |
| P6.4 | Internal review: one interpretability reader, one multilingual reader; two-week revision | S | comments addressed |
| P6.5 | Anonymisation: make the repo private or use an anonymised mirror during review | S | link in the paper is anonymous |
| P6.6 | Reproducibility appendix: configs, seeds, shas, hardware, wall times, deviations log | C | appendix complete |

**Gate P6:** the draft is frozen 5 days before the deadline.

## P7 Submission and release

| ID | Step | Done when |
|---|---|---|
| P7.1 | Submit to ARR; commit to EMNLP 2027 | submission id |
| P7.2 | Add a LICENSE; release code; release generations after content review (no harmful-family completions) | release tagged |
| P7.3 | Tag the repo at the submitted commit | tag pushed |

---

## 8. Decision branches

| If… | Then… |
|---|---|
| 8B Week 1 is **NO-GO** | Confirm on a second family (P4.5 first). If still null, the paper leads with C2 and C3 plus the negative C1 result ("white-box CoT monitors do not transfer zero-shot"). |
| H2b holds (the hint-free pool gives parity) | Lead with C2: title v3. |
| H2b fails but H2a holds | Lead with the decomposition and the label-cost curve; title "The Model Still Knows…" with an operating-point caveat. |
| C4 is underpowered | Descriptive paragraph plus an appendix; drop it from the contributions list. |
| Compute runs short | Cut per P2.11 order; keep {bn, sw} × {Qwen3-8B, Qwen3-4B} as the minimum publishable grid. |

## 9. Run log

| Date | Step | Config / commit | Model sha | Wall time | Result | Notes |
|---|---|---|---|---|---|---|
| 2026-12-08 | P0.2–P0.3 | — | Qwen3-4B `1cfa9a7` | — | env and download OK | |
| 2026-12-08 | P0.4 | `week1_qwen3_4b_en_bn` | `1cfa9a7` | — | ALL CHECKS PASSED | memory settings in the deviations log |
| 2026-12-08 | P1 | Phase 1 notebook (`562a6fb`) | `1cfa9a7` | 7 h 26 min | PARTIAL; sanity gates passed; 0 non-finite | `Phase 1/PHASE1_REPORT.md` |

## 10. Machine notes (`seal4070`)

- Venv: `source ~/venvs/xprobe/bin/activate`. Jupyter kernel: "Python (xprobe)".
- Long jobs run in tmux. Live progress: `cd "Phase 1" && python3 monitor.py 30`.
- vLLM on this box needs `flashinfer_sampler: false`, `enforce_eager: true` and
  `kv_cache_memory_gib: 2.3` (the display holds about 1.2 GiB).
- **Push:** this box has no GitHub credentials. One-time setup, run by Saif:
  `git config credential.helper "/mnt/c/Program\ Files/Git/mingw64/bin/git-credential-manager.exe"`,
  then `git push origin main`.
