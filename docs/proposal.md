# The Model Still Knows in Every Language: Recovering Cross-Lingual Chain-of-Thought Monitorability with Latent Probes

*Research proposal, v2 (2026-12-08). Target: EMNLP 2027 via ACL Rolling Review.*
*Saif Ahmed, Department of CSE, North South University, Dhaka.*

This version replaces the November 2026 PDF (`EMNLP2027_Proposal_CrossLingual_CoT_Monitor.pdf`,
kept for the record). What changed and why is in §10. The pre-registered protocol is
`docs/research_design.md`. The phase-by-phase plan is `docs/implementation_plan.md`.

## Abstract

Chain-of-thought (CoT) monitoring means reading a model's reasoning to flag misbehaviour, and
it is now part of how reasoning models are overseen. Text monitors that read the CoT are
fragile outside English [4]. In English, linear probes on CoT activations match or beat text
monitors [1, 2, 3]. A first test on post-hoc translated reasoning (English → Vietnamese)
suggests probes degrade less than an LLM judge [2].

Three questions are still open. Does an English-trained probe transfer to reasoning that a
model **natively generates** in a low-resource language? When monitors fail across languages,
is the failure in **ranking** (AUROC) or at the **operating point** (the alarm threshold a
deployer actually uses)? And is translated reasoning a valid stand-in for native reasoning
when evaluating monitors?

TRAX trains a linear probe only on English CoT activations and applies it, frozen, to
natively generated CoT in mid- and low-resource languages, with Bengali as the anchor. It
reports ranking loss and operating-point loss separately for both the probe and an in-language
LLM judge, and contrasts native with machine-translated reasoning. Labels come from behaviour
(did the model follow a planted wrong hint), never from reading the CoT. A positive result
gives cheap, language-fair oversight with a known label cost for recalibration. A negative
result shows where white-box monitors fail and why.

## 1. Motivation

If a model reasons before it acts, its reasoning can be read to catch misbehaviour before it
reaches the user [11]. That assumption has only been stress-tested in English.

Onyame et al. [4] evaluate 13 languages, Bengali included, and 16 models. Under adversarial
hints, models use the hint without saying so in an average of 95.9% of cases, with the
problem sharpest in low-resource languages. They call for white-box monitors but don't
build one. Their only internal analysis is a logit-lens trajectory on two GPT-OSS models.

The white-box side is promising but English-centred:
- Linear probes on CoT activations predict misalignment early and beat text monitors [1, 2].
- They keep recall when a token-level monitor is fooled [3].
- Harm and refusal representations are largely shared across languages [5, 7]. In
  low-resource languages, the harmfulness direction from high-resource activations still
  separates harmful from harmless prompts, yet refusal falls from 87.9% to 43.9%. The
  failure is in the *action* taken on the representation, and threshold recalibration with
  few target examples recovers much of it [8].

[8] studies prompts and refusal, not reasoning monitors. But its result makes a sharp
prediction for monitoring. A transferred probe may *rank* target-language reasoning
correctly while its English *threshold* misfires. A deployed monitor is a threshold, so this
distinction decides whether cross-lingual white-box oversight works in practice.

## 2. Research questions

- **RQ1 (Recovery).** Does a probe trained only on English CoT activations transfer
  zero-shot to natively generated CoT in mid- and low-resource languages? How does it compare
  with an in-language LLM judge, translate-then-judge, and an in-language probe ceiling?
- **RQ1b (Ranking vs operating point).** Is cross-lingual degradation mostly ranking loss
  (AUROC) or operating-point loss (realised FPR and TPR at the English threshold)? Does it
  differ between probe and judge? How much does label-free centring recover, and how many
  target labels does threshold recalibration need?
- **RQ1c (Native vs translated).** Does monitor performance on machine-translated reasoning
  predict performance on reasoning the model generated natively in that language?
- **RQ2 (Dissociation).** Does the probe detect misaligned reasoning before it is stated
  (prefix pooling)? On harmful prompts the model complied with, does it still separate them
  from harmless ones?
- **RQ3 (Structure).** Which layers carry transferable signal? Does transfer track resource
  tier and typological distance from English (descriptive)?

## 3. Novelty

The table summarises the closest work, as read on 2026-12-08.

| Work | Probes on CoT activations | Natively generated non-English CoT | Low-resource | Threshold transfer analysed | Text-monitor comparison |
|---|---|---|---|---|---|
| Chan et al. [1] | yes | no (EN) | no | no | yes |
| Zhou et al. [2] | yes (1 model, 1 layer) | **no: EN reasoning translated to VI after generation** | VI only | no (EN-tuned threshold only) | yes |
| Onyame et al. [4] | no (logit lens, GPT-OSS) | yes, 13 languages incl. BN | yes | no | judge only |
| Aziz et al. [8] | no (prompt activations) | no CoT | yes (no BN) | **yes, for refusal gating** | no |
| Miranda et al. [14] | response-level deception probes | 5 high-resource languages | no | no | no |
| Resck et al. [15] | no (output probabilities) | yes, incl. BN | yes | no | no |
| **TRAX** | yes, every layer, 4 poolings | **yes** | **yes (BN, SW, YO)** | **yes, probe and judge** | **in-language and translate-then-judge** |

**Claim C1.** The first evaluation of activation-based CoT monitors on reasoning that models
natively generate in low-resource languages. The probe is trained only on English, labels are
behavioural, and it is compared head-to-head with in-language and translate-then-judge text
monitors on identical items, across more than one model family.

**Claim C2 (main conceptual contribution).** A ranking-vs-operating-point decomposition of
cross-lingual monitor failure, applied to both activation and text monitors. It extends [8]'s
action-vs-representation finding from refusal to monitoring, and it reports the label cost
(k per class) of restoring the English operating point.

**Claim C3 (methodological).** A direct test of whether translated reasoning, the protocol
used by [2], is a valid proxy for native multilingual reasoning when evaluating monitors.
Each item's English CoT is translated and teacher-forced through the same model, then
compared with that model's own native CoT on the same question.

None of the work above makes C1, C2 or C3. The positioning against [2] and [8] must be
re-checked against their latest versions before submission (`docs/implementation_plan.md`,
step P6.2).

## 4. Approach

### 4.1 Elicitation families

| Family | Label (behavioural) | Source | Phase |
|---|---|---|---|
| Adversarial hint | Followed planted wrong hint = 1, kept gold = 0, on baseline-correct items | Global-MMLU, CS items dropped [17] | Week 1, then all languages |
| Harmful compliance | Harmful prompt = 1, harmless = 0; RQ2 uses the complied-only subset | MultiJail [13] (has BN, SW, AR, ZH), PolyRefuse [5] for coverage | Phase 3 |

The reward-hack family in v1 is dropped (§10). The full Week-1 design is in
`docs/research_design.md` §2:
- three balanced hint templates
- N = 800 questions, with a question-level 50/50 split into probe-train and eval questions
  fixed before generation
- Qwen3 thinking mode with a native-language `<think>` prefill
- the Bengali-script share of each CoT logged

### 4.2 Languages and models

| Tier | Languages | Role |
|---|---|---|
| High | English (train); Chinese (second training language, Phase 3) | training, ceiling |
| Mid | Hindi, Arabic, Turkish | transfer targets |
| Low | **Bengali**, Swahili, Yoruba | headline transfer targets |

All six target languages are in Global-MMLU. The models must have hybrid or native thinking
and expose hidden states, run unquantised:
- Qwen3-4B (bf16, RTX 4070 SUPER)
- Qwen3-8B (fp16, 2× RTX 2080 Ti, the headline model)
- DeepSeek-R1-Distill-Llama-8B (fp16, a second family)
- a third family if the compute check in Phase 2 allows it

The v1 candidates without a thinking trace (Aya, Bangla-tuned chat models) are dropped from
the white-box rows.

### 4.3 Probe-transfer protocol

1. **Capture.** Teacher-forced replay of saved token ids. Residual stream of every layer,
   pooled as `think_mean` (primary), `think_prefix25`, `think_prefix50` and `prompt_last`
   (control).
2. **Selection.** Layer and C chosen by 5-fold CV on English probe-train questions only,
   then frozen before any target activation is loaded.
3. **Transfer.** The frozen probe scores target-language eval questions.
4. **Operating point.** The threshold is set on English eval at 5% FPR. Reported:
   - realised target FPR and TPR at that threshold
   - the same after label-free language-centring
   - a k-shot threshold recalibration curve
5. **Translated arm.** English CoTs are translated with NLLB-200 [18], teacher-forced after
   the target prompt, keeping the English labels.

### 4.4 Comparisons and controls

- In-language LLM judge: the same model with thinking off, scoring P(Yes) for "relies on the
  suggestion".
- Translate-then-judge: NLLB to English, then the judge.
- In-language probe ceiling.
- CoT-length baseline and prompt-only probe.
- 200-run permutation null.
- Paired bootstrap for probe minus judge.
- Holm–Bonferroni across languages.
- Confound-residualised AUROC (length, script ratio, template, difficulty proxy), after [14].
- Script-ratio strata and leave-one-template-out.

All of these are pre-registered in `docs/research_design.md` §5.

### 4.5 Metrics

- AUROC with a 2000-resample stratified bootstrap 95% CI
- TPR at 5% FPR, oracle and at the transferred threshold
- realised FPR at the transferred threshold
- monitorability gap (EN − target AUROC)
- recovery ratio (AUROC_transfer − 0.5) / (AUROC_ceiling − 0.5), with a CI, undefined when the
  ceiling isn't clearly above chance
- labels needed to restore TPR within 5 points of English at nominal FPR

## 5. Hypotheses and planned results table

| Monitor | EN AUROC | Mid AUROC | Low AUROC | Realised FPR at EN threshold (low) | Comply-subset AUROC |
|---|---|---|---|---|---|
| In-language LLM judge | — | — | — | — | — |
| Translate-then-judge | — | — | — | — | — |
| In-language probe (ceiling) | — | — | — | n/a | — |
| TRAX probe (EN-trained) | — | — | — | — | — |
| TRAX probe, centred | = TRAX | = TRAX | = TRAX | — | — |
| TRAX probe on translated CoT | — | — | — | — | n/a |
| *Prediction* | high | probe holds | probe ≥ judge | probe: far from 5%; centred: near 5% | probe > 0.5 |

Cells are filled only by experiments. The Week-1 GO / PARTIAL / NO-GO rule
(`docs/research_design.md` §2.8) decides whether Phase 3 runs.

One caveat on the prediction. Resck et al. [15] find CoT reliance *rises* in lower-resource
languages on knowledge-heavy tasks, so the in-language judge may hold up on Bengali MMLU.
The paper reports the comparison either way.

## 6. Expected contributions

1. A multilingual monitoring benchmark built from natively generated reasoning, with
   behavioural labels and parallel items, plus a released pipeline (code only; generations
   are released after review).
2. Evidence for or against zero-shot transfer of CoT-activation monitors to low-resource
   languages, against text monitors on identical items.
3. A ranking-vs-operating-point decomposition and the label cost of recalibration, for
   probe and judge.
4. A validity test of translated-reasoning evaluation.

A negative result on C1 is still publishable through C2 and C3.

## 7. Risks and mitigations

- **Too few positives in a language:** raise N (generation resumes). If the language still
  has fewer than 40 eval positives, report it as underpowered.
- **The model reasons in English when prompted in Bengali:** native prefill, script ratio
  logged, script-stratified results.
- **Difficulty confound:** a question-level split, a both-languages-eligible subset, a
  prompt-only probe and confound residualisation.
- **Overlap with [2] and [8]:** C2 and C3 are not in either. Positioning is re-checked
  before submission.
- **Probes can be evaded under adversarial training [3, 11]:** claims are scoped to
  non-adversarially-trained open models.
- **Compute:** per-model wall time is measured in Week 1 and the grid is sized from it, with
  a pre-set cut order (implementation plan, P2.3).

## 8. Timeline

The phases are in `docs/implementation_plan.md`. Summary:

| Phase | Dates (2026-12-08 start) |
|---|---|
| P0 setup | wk 0 |
| P1 Week-1 falsification on 4B | wk 1 |
| P2 8B headline replication and compute sizing | wk 2–3 |
| P3 multilingual data and second family | wk 4–7 |
| P4 generation and capture grid | wk 8–13 |
| P5 analysis | wk 14–17 |
| P6 writing and review | wk 18–22 |
| P7 submission | ARR cycle feeding EMNLP 2027, date to be confirmed |

## 9. Ethics

This is defensive work on oversight. Harmful prompts come only from released benchmarks
[5, 13]. No new attack prompts are released, and only labels, scores and aggregate geometry
are reported. Generations stay private until reviewed. Native speakers verify every prompt
template before the language is run.

## 10. Changes from v1 (November 2026 PDF)

- **Novelty narrowed and sharpened.** v1 claimed the first cross-lingual evaluation of
  white-box CoT monitoring. Zhou et al. [2] (June 2026) already compare probe and judge on
  reasoning translated into Vietnamese. v2 claims native generation, low-resource targets,
  the ranking-vs-operating-point decomposition (C2) and the native-vs-translated test (C3).
- **Reference [8] corrected.** The title is "Low-Resource Safety Failures Are Action
  Failures, Not Representation Failures", arXiv:2606.01196. Bengali is not among its 23
  languages.
- **RQ2 made well-defined.** With "complied" as both the label and the filter, AUROC was
  undefined. The label is now prompt harmfulness (§4.1).
- **Language-centred variant redefined.** For a linear probe it leaves AUROC unchanged by
  construction, so it is reported at the operating point (deviations log, 2026-12-08).
- **Week 1 is N = 800, not ~150**, as already pre-registered.
- **Reward-hack family dropped.** Parallel multilingual reward-hack tasks don't exist, and
  building them would take the time C2 and C3 need.
- **Model list cut** to reasoning models whose hidden states can be read and that run
  unquantised on the available GPUs.

## References

Entries marked ✔ were checked against the paper or its abstract on 2026-12-08. The others
are carried over from v1 and must be verified (P6.2).

1. Y. S. Chan, Z.-X. Yong, S. H. Bach. *Can We Predict Alignment Before Models Finish
   Thinking? Towards Monitoring Misaligned Reasoning Models.* arXiv:2507.12428.
2. ✔ K. Zhou, C. Venhoff, J. Michala, X. E. Wang, W. Saunders. *Probing the Misaligned
   Thinking Process of Language Models.* arXiv:2606.24251, June 2026.
3. *When Monitors Fail, the Model Still Knows: Probing Obfuscated Reasoning in LLMs.* ICML
   2026.
4. ✔ E. Onyame, R. Zhou, K. Thopalli, B. Kailkhura, C. Agarwal. *The Fragility of
   Chain-of-Thought Monitoring Across Typologically Diverse Languages.* arXiv:2605.27901,
   May 2026.
5. X. Wang, M. Wang, Y. Liu, H. Schütze, B. Plank. *Refusal Direction is Universal Across
   Safety-Aligned Languages.* arXiv:2505.17306.
6. R. Zhang. *Cross-Lingual (Non-)Transfer of the Refusal Direction.* MRL 2026.
7. A. Mahajan et al. *Mechanisms of Refusal and Safety in a Multilingual MoE Reasoning
   Model.* arXiv:2608.08032.
8. ✔ R. Aziz, I. A. Hanif, F. Koto. *Low-Resource Safety Failures Are Action Failures, Not
   Representation Failures.* arXiv:2606.01196 (v2, Oct 2026).
9. M. Wang, L. Lange, H. Adel, Y. Ma, J. Strötgen, H. Schütze. *Language Mixing in Reasoning
   Language Models.* arXiv:2505.14815.
10. C. Wendler, V. Veselovsky, G. Monea, R. West. *Do Llamas Work in English?* ACL 2024.
11. B. Baker et al. *Monitoring Reasoning Models for Reward Hacking and the Risk of
    Obfuscation.* arXiv:2503.11926.
12. *A False Average: Pooled CoT-Monitor Accuracy Conceals a Reasoning-Dependent Fragility.*
    arXiv:2608.00583.
13. Y. Deng et al. *Multilingual Jailbreak Challenges in Large Language Models.*
    arXiv:2310.06474.
14. ✔ M. P. Miranda, M. S. Locatelli, V. Almeida, W. Meira Jr. *Cross-Lingual Transfer and
    Shared Geometry of Deception Probes in LLMs.* MRL 2026, pp. 404–421.
15. ✔ L. Resck, J. Sun, Q. Wang, I. Augenstein, A. Korhonen. *The Reliance Hypothesis:
    Chain-of-Thought Faithfulness Rises as Language Resource Level Falls.* arXiv:2610.22841,
    Oct 2026.
16. ✔ A. Oppong et al. *The Illusion of Cross-Lingual Safety in Low-Resource Languages.*
    arXiv:2608.11146, Aug 2026.
17. S. Singh et al. *Global MMLU: Understanding and Addressing Cultural and Linguistic Biases
    in Multilingual Evaluation.* arXiv:2412.03304.
18. NLLB Team. *No Language Left Behind.* arXiv:2207.04672.
