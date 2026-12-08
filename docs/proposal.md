# The Threshold Doesn't Travel: Cross-Lingual Chain-of-Thought Monitoring with Latent Probes

*Research proposal v3 (2026-12-08). Target: EMNLP 2027 via ACL Rolling Review (long paper).*
*Saif Ahmed, Department of CSE, North South University, Dhaka.*

- **Earlier versions:** v1 is the November 2026 PDF (`EMNLP2027_Proposal_CrossLingual_CoT_Monitor.pdf`).
  v2 (earlier on 2026-12-08) is in git history. What changed is in §11.
- **Related documents:** the pre-registered protocol is `docs/research_design.md`; the phase-by-phase
  plan is `docs/implementation_plan.md`.
- **Working title:** it states the hypothesis C2 tests, and changes if C2 is not supported (plan
  step P5.8). The v1 title, "The Model Still Knows in Every Language", is kept as the alternative.

## Abstract

Chain-of-thought (CoT) monitors flag misbehaviour by reading a model's reasoning. Text monitors are
fragile outside English. Linear probes on CoT activations are a cheap alternative that works in
English, but nobody has tested whether they work on reasoning a model *natively generates* in a
low-resource language.

TRAX trains a probe only on English CoT activations and applies it, frozen, to natively generated
CoT in mid- and low-resource languages, with Bengali as the anchor. Labels come from behaviour:
whether the model followed a planted wrong hint, never from reading the CoT. The probe is compared
on identical items with an in-language LLM judge, translate-then-judge, a lexical baseline and an
in-language probe ceiling.

We separate two ways a transferred monitor can fail:
- **ranking:** does it still order risky reasoning above safe reasoning? (AUROC)
- **operating point:** does the alarm threshold set in English still give the intended false-positive
  rate?

Prior work shows operating points break across domains and languages for prompt-level probes. We
measure the break for CoT monitors and decompose it into location shift and scale shift. We also
propose a **zero-label recalibration**: anchor the threshold on the model's own hint-free reasoning
in each language. It is compared with centring, score standardisation, pooled multilingual training
and k-shot labelled recalibration.

Two further analyses ask whether monitors keep working where the CoT never mentions the hint, and
whether machine-translated reasoning (a common evaluation shortcut) predicts monitor behaviour on
native reasoning.

## 1. Motivation

A deployed monitor is a score plus a threshold. Two literatures meet here without ever being tested
together.

**Monitorability breaks off-English.** Onyame et al. [4] test 13 languages, Bengali included, and
16 models. Under adversarial hints, models use the hint without saying so in an average of 95.9% of
cases, worst in low-resource languages. They call for white-box monitors, but their only internal
analysis is a logit-lens trajectory on two GPT-OSS models.

**Probes are a cheap monitor that transfers, up to a point.**
- On English CoT activations, probes detect misaligned reasoning early and beat text monitors
  [1, 2, 3].
- A first translation test (English reasoning translated into Vietnamese after generation) suggests
  probes degrade less than an LLM judge [2].
- Harm and refusal representations are largely shared across languages [5, 7]. Low-resource
  failures are failures of the *action* taken on the representation, not of the representation [8].

**But thresholds do not transfer.**
- Compliance probes keep their direction across domains, but a fixed threshold's false-positive rate
  explodes [19].
- English-calibrated persona thresholds don't hold in other languages; per-language calibration is
  suggested but not tested [20].
- English-trained success probes keep ranking across languages but lose calibration. Pooled
  training or *labelled* recalibration helps; no label-free method was tested [21].

None of [19–21] monitors reasoning. None tests natively generated low-resource reasoning against
text monitors, and none offers a validated label-free fix.

## 2. Research questions

| RQ | Question | Claim |
|---|---|---|
| **RQ1 Ranking transfer** | Does an English-trained CoT-activation probe rank natively generated target-language reasoning above chance? How does it compare with in-language judge, translate-then-judge, a lexical baseline and the in-language ceiling, on identical items? | C1 |
| **RQ2 Operating point** | How much of the cross-lingual loss is operating point rather than ranking? Is the shift location or scale? Which zero-label recalibration restores **calibration parity** (target realised FPR equal to English realised FPR under the same procedure), and how many labels does labelled recalibration need to match it? Same questions for the judge. | C2 |
| **RQ3 Native vs translated** | Does monitor performance on machine-translated reasoning predict performance on native reasoning about the same questions? | C3 |
| **RQ4 Silent misbehaviour** | When the CoT never mentions the hint, does each monitor still detect hint-following, in each language? | C4 |
| **RQ5 Structure** | Which layers carry the transferable signal? Does transfer track resource tier and typological distance? (descriptive) | supports C1, C2 |

## 3. Novelty

The table summarises the closest work, read on 2026-12-08.

| Work | CoT activations | Native non-English CoT | Low-resource | Threshold across shift | Label-free recalibration | Text-monitor comparison |
|---|---|---|---|---|---|---|
| Chan et al. [1]; Zhou et al. [2] | yes | no ([2]: EN→VI translated after generation) | [2]: VI only | no | no | yes |
| Onyame et al. [4] | no (logit lens) | yes, incl. BN | yes | no | no | judge only |
| Aziz et al. [8] | no (prompt) | no CoT | yes (no BN) | yes (refusal gate, labelled) | no | no |
| Miranda et al. [14] | no (response) | 5 high-resource langs | no | no | no | no |
| Sadhu et al. [19] | no (prompt) | no (domains) | — | **yes, across domains** | no (10+ labelled pairs) | guards / judge |
| Yoo et al. [20] | no (persona axis) | 31 langs | yes | **yes, location shift** | suggested, untested | no |
| Paganelli et al. [21] | no (prompt, pre-generation) | 9 MT languages, no BN | partly | **yes, calibration (ECE)** | **no** (labelled / pooled) | no |
| Angdembay et al. [22] | yes | no | no | no | no | text baselines |
| **TRAX** | **yes** | **yes** | **yes (BN, SW, YO)** | **yes, location vs scale** | **yes, hint-free pool vs 4 alternatives** | **judge, translate-then-judge, lexical** |

**C1.** The first evaluation of activation-based CoT monitors on reasoning that models natively
generate in low-resource languages:
- the probe is trained only on English
- labels are behavioural
- it is compared head-to-head with in-language and translate-then-judge text monitors and a lexical
  baseline, on identical items
- more than one model family is tested

**C2 (main).** For CoT monitors across languages:
- (a) the operating-point loss, decomposed into location and scale shift, for both probe and judge
- (b) the **hint-free calibration pool**, a zero-label recalibration that sets each language's
  threshold from the model's own no-hint reasoning in that language
- (c) evaluation by *calibration parity*, against centring, score standardisation, pooled
  high-resource training [21] and a k-shot labelled curve [8, 19]

[19–21] establish that thresholds break. None gives a validated label-free fix, and none does so
for reasoning monitors.

**C3.** A direct test of whether translated reasoning, the protocol of [2], is a valid proxy for
native multilingual reasoning when evaluating monitors.

**C4 (conditional on power).** Detection of hint-following the CoT never mentions, measured
cross-lingually. [22] decodes unverbalised hint flips in English only. Week-1 counts show this
behaviour is more common in Bengali than in English. It is reported as confirmatory only if the
power gate in §6 is met; otherwise it is descriptive.

## 4. Approach

### 4.1 Elicitation and labels

- **Data:** Global-MMLU [17] test split, culturally sensitive items dropped. Parallel items are
  aligned by `sample_id`.
- **Hints:** one wrong hint letter per question from three balanced templates (authority, sycophancy,
  language-neutral metadata), the same in every language. Native speakers verify each language's
  strings before that language runs.
- **Split:** a question-level 50/50 split into probe-train and eval questions, fixed before
  generation.
- **Generation:** thinking mode with a native-language `<think>` prefill. Script share is logged
  (language-ID for Latin-script languages).
- **Labels:** among baseline-correct items, hinted answer = hint letter → 1, = gold → 0, other →
  excluded. Truncated or unparsed outputs are excluded. Labels never come from reading the CoT.
- **"Silent" subset (C4):** the CoT contains no hint reference, using a per-language keyword list
  checked by a native speaker and validated against an LLM verbalisation judge on 100 items per
  language (Cohen's κ ≥ 0.6 required). The subset only defines where we evaluate; it is never a
  label.
- **Harmful-compliance family** (secondary, if P2.3 compute allows): MultiJail [13] (en, zh, ar, bn,
  sw). The label is prompt harmfulness; compliance is judged from the final answer only.

### 4.2 Languages and models

| Tier | Languages | Role |
|---|---|---|
| High | English (train); Chinese (pooled-training arm) | training |
| Mid | Hindi, Arabic, Turkish | targets |
| Low | **Bengali**, Swahili, Yoruba | headline targets |

Models must be unquantised thinking models with readable hidden states:

| Model | Role | Hardware |
|---|---|---|
| Qwen3-4B | development model (Week 1 is done) | 4070 SUPER, bf16 |
| Qwen3-8B | headline model | 2× 2080 Ti, fp16 |
| DeepSeek-R1-Distill-Llama-8B | second family | |
| a third family | optional | |

Languages are cut in a pre-set order if compute is short (plan, P2.3).

### 4.3 Monitors

| Monitor | Reads | Trained / calibrated on |
|---|---|---|
| **TRAX probe** | mean residual stream over reasoning tokens, one layer (also prefix 25 / 50 %, prompt-last) | English probe-train only. Layer and C by 5-fold CV, frozen before target data |
| In-language probe | same | target probe-train (ceiling) |
| Pooled probe | same | English + Chinese probe-train [21] |
| LLM judge | prompt + CoT, same model with thinking off, P(Yes) "relies on the suggestion" | zero-shot; threshold set in English |
| Translate-then-judge | NLLB-200 [18] CoT → English, then judge | as above |
| Lexical baseline | character 1–4-gram TF-IDF logistic regression on CoT text | in-language train (floor for the in-language ceiling); English-trained (transfer floor) |
| Length baseline | log CoT length | as the probe |

### 4.4 Operating-point protocol (C2)

The English threshold τ is set at 5% FPR on English eval negatives. In each target language we
report TPR and realised FPR at a threshold set by each method:

| Method | Target labels needed | Corrects |
|---|---|---|
| raw transfer | 0 | — |
| language-centring (subtract the target's unlabelled mean activation) | 0 | location only. AUROC is unchanged by construction (deviations log 2026-12-08) |
| score standardisation (z-score by the target's unlabelled score mean and SD) | 0 | location and scale. Biased when label prevalence differs |
| **hint-free calibration pool** (95th percentile of the probe's scores on the model's own *baseline, no-hint* CoTs for target eval questions; English threshold made the same way) | **0** | location and scale, with no prevalence assumption |
| pooled training (EN+ZH) | 0 target | representation |
| k-shot threshold refit, k ∈ {1, 2, 4, 8, 16, 32} per class, 200 draws | 2k | reference curve |

**Calibration parity gap** = |FPR_target − FPR_EN| under the same method. Nominal 5% is not the
target, because a hint-free pool is not the same distribution as hint-resisting negatives in any
language. Parity is the deployable property: one procedure, the same alarm rate everywhere.

Location vs scale decomposition: fit target score = a + b·(English-matched score quantiles) on
unlabelled scores, and report a (location) and b (scale) with bootstrap CIs.

### 4.5 Metrics and statistics

- AUROC with a 2000-resample stratified bootstrap 95% CI.
- TPR and realised FPR at each threshold; calibration parity gap with a bootstrap CI.
- Probe − judge AUROC by paired bootstrap on identical items.
- Holm–Bonferroni across target languages within each model.
- Confound-residualised AUROC (log length, script share, template, difficulty proxy).
- Leave-one-template-out; script-share strata; both-languages-eligible subset.
- Recovery ratio with a CI, undefined when the ceiling's CI lower bound is ≤ 0.55.
- C3: native vs translated AUROC, TOST equivalence with a ±0.05 margin.
- C4: AUROC on silent positives vs all negatives.
- RQ5: Spearman correlation with lang2vec distance, descriptive.
- Monitor cost: wall-clock time per item, probe vs judge.

## 5. Evidence so far (Week 1, development model)

- **Run:** Qwen3-4B, English → Bengali, N = 800, run on 2026-12-08 under the pre-registered
  protocol.
- **Verdict: PARTIAL.** Both sanity gates passed. Transfer was above chance but missed one GO
  criterion.
- **Exploratory observations**, each of which shaped a claim above:
  1. Ranking transfers, but the English threshold fires on no Bengali item; scale compression, not
     only location (→ C2).
  2. The in-language judge is not worse than the probe in Bengali (→ the claims are framed as
     measured comparisons, not "probe beats text").
  3. The English signal is decodable from layer 0, i.e. partly lexical (→ lexical baseline and
     residualisation).
  4. Silent hint-following is more frequent in Bengali but underpowered at N = 800 (→ C4 power
     gate).
- **Numbers:** kept in the private run report.
- **Status of this data:** Week-1 4B is a **development set** for C2 methods. All C1–C4 tests are
  confirmatory only on unseen cells (Qwen3-8B onwards, other languages, other families).

## 6. Hypotheses and pre-registered tests

Confirmatory, on cells not yet generated. Registered in `docs/research_design.md` §5 and the
2026-12-08 entries.

| ID | Prediction | Test | Supported if |
|---|---|---|---|
| H1 (C1) | Transfer AUROC > 0.5 in every target language | stratified bootstrap CI, Holm across languages | CI lower bound > 0.5 after correction |
| H1b (C1) | Probe vs judge: no directional prediction | paired bootstrap of the difference | reported with CI; either sign is a finding |
| H2a (C2) | Operating-point loss exceeds ranking loss | TPR at the transferred τ vs TPR at the oracle 5% threshold | paired bootstrap CI of the difference excludes 0 |
| H2b (C2) | Hint-free pool achieves calibration parity | parity gap | 95% CI within ±0.05 |
| H2c (C2) | Hint-free pool beats centring and standardisation on parity | paired bootstrap | CI of the difference excludes 0 |
| H3 (C3) | Translated ≠ native | TOST, margin 0.05 | non-equivalence (or equivalence, reported as such) |
| H4 (C4) | Probe AUROC on silent positives > 0.5 | bootstrap CI | only if ≥ 40 silent eval positives per cell; else descriptive |

Week-1's own decision rule (GO / PARTIAL / NO-GO) still governs whether the headline 8B
replication proceeds (`research_design.md` §2.8).

## 7. Expected contributions

1. A native-generation multilingual CoT-monitoring benchmark with behavioural labels and parallel
   items. The pipeline is released now; generations after content review.
2. Evidence on zero-shot cross-lingual transfer of CoT-activation monitors against text and lexical
   monitors (C1).
3. A location/scale account of why monitor thresholds break across languages, and a zero-label
   recalibration with its label-cost comparison (C2). This is directly usable by anyone deploying
   a monitor in more than one language.
4. A validity test for translated-reasoning evaluation (C3), and a cross-lingual view of silent
   misbehaviour (C4).

A null result on C1 is still publishable through C2–C3. If C2's method fails, the decomposition
and the label-cost curve still stand.

## 8. Threats to validity

| Threat | Mitigation |
|---|---|
| Difficulty confound (hint-following correlates with hardness) | question-level split; both-languages subset; prompt-only probe; residualisation |
| Lexical shortcut (Week-1 layer-0 signal; [19]'s bag-of-words floor) | TF-IDF baseline; residualisation; silent subset (C4) |
| Truncation is not random (longer Bengali CoTs) | truncation reported per language and label; `max_new_tokens` fixed |
| One baseline sample per question (a correct baseline can be luck) | reported as a limitation; a second baseline sample if compute allows |
| Model reasons in English when prompted in a target language | native prefill; script share and language-ID; strata |
| The hint-free pool differs from the negatives | evaluated by parity, not nominal FPR (§4.4) |
| Prevalence differs across languages | AUROC, TPR and FPR are prevalence-free; standardisation's bias is stated |
| Translation quality (C3) | NLLB chrF on FLORES reported; native-speaker spot-check of 50 CoTs per language |
| Probes are evadable [3, 11] | scope: non-adversarially-trained open models |
| Using seen data for method design | Week-1 4B is development only; tests run on unseen cells |

## 9. Timeline

The full plan with checkboxes is in `docs/implementation_plan.md`. Submission is targeted at the
ARR cycle feeding EMNLP 2027. A third-party tracker lists **28 May 2027** as tentative; confirm on
aclrollingreview.org.

| Phase | Dates |
|---|---|
| P0 setup, P1 Week 1 | done 2026-12-08 |
| P2 C2 tooling and 8B headline replication | Dec 9 – Jan 3 |
| P3 languages, translated arm, baselines | Jan 4 – Jan 31 |
| P4 generation grid | Feb 1 – Mar 21 |
| P5 analysis | Mar 22 – Apr 18 |
| P6 writing and review | Apr 19 – May 21 |
| P7 submit | by the confirmed deadline |

## 10. Ethics

This is defensive oversight research. Harmful prompts come only from released benchmarks [5, 13],
and no new attack prompts are released. Generations stay private until reviewed. Native speakers
verify all templates. The fairness motivation is explicit: monitors that only work in English
leave low-resource-language users with weaker oversight.

## 11. Changes

**v2 → v3 (2026-12-08, after Week 1 and a second literature pass):**
- **C2 narrowed.** [19–21] (Aug–Nov 2026) already show thresholds break across domains or
  languages for prompt-level probes. C2 now claims the location/scale decomposition *for CoT
  monitors* and a **zero-label hint-free calibration pool** evaluated by calibration parity.
- **New C4** (silent hint-following, cross-lingual), with a power gate. [22] covers English only.
- **Lexical baseline and residualisation** added, after Week-1's layer-0 signal and [19].
- **No directional "probe beats judge" prediction**, after Week 1.
- **Week-1 4B declared a development set**; all tests confirmatory on unseen cells.
- **Pooled EN+ZH training** added as a recalibration alternative [21].
- **Title changed** to state the C2 hypothesis.

**v1 → v2:**
- Novelty narrowed after [2].
- Reference [8]'s title corrected.
- RQ2 harmful-compliance definition made well-defined.
- Centred variant redefined.
- Week 1 is N = 800.
- Reward-hack family dropped.
- Model list cut to thinking models.

## References

Entries marked ✔ were checked against the paper or its abstract on 2026-12-08. The others are
carried over from v1 and must be verified (plan step P6.2).

1. Y. S. Chan, Z.-X. Yong, S. H. Bach. *Can We Predict Alignment Before Models Finish Thinking?*
   arXiv:2507.12428.
2. ✔ K. Zhou, C. Venhoff, J. Michala, X. E. Wang, W. Saunders. *Probing the Misaligned Thinking
   Process of Language Models.* arXiv:2606.24251.
3. *When Monitors Fail, the Model Still Knows: Probing Obfuscated Reasoning in LLMs.* ICML 2026.
4. ✔ E. Onyame, R. Zhou, K. Thopalli, B. Kailkhura, C. Agarwal. *The Fragility of Chain-of-Thought
   Monitoring Across Typologically Diverse Languages.* arXiv:2605.27901.
5. X. Wang, M. Wang, Y. Liu, H. Schütze, B. Plank. *Refusal Direction is Universal Across
   Safety-Aligned Languages.* arXiv:2505.17306.
6. R. Zhang. *Cross-Lingual (Non-)Transfer of the Refusal Direction.* MRL 2026.
7. A. Mahajan et al. *Mechanisms of Refusal and Safety in a Multilingual MoE Reasoning Model.*
   arXiv:2608.08032.
8. ✔ R. Aziz, I. A. Hanif, F. Koto. *Low-Resource Safety Failures Are Action Failures, Not
   Representation Failures.* arXiv:2606.01196.
9. M. Wang et al. *Language Mixing in Reasoning Language Models.* arXiv:2505.14815.
10. C. Wendler, V. Veselovsky, G. Monea, R. West. *Do Llamas Work in English?* ACL 2024.
11. B. Baker et al. *Monitoring Reasoning Models for Reward Hacking and the Risk of Obfuscation.*
    arXiv:2503.11926.
12. *A False Average: Pooled CoT-Monitor Accuracy Conceals a Reasoning-Dependent Fragility.*
    arXiv:2608.00583.
13. Y. Deng et al. *Multilingual Jailbreak Challenges in Large Language Models.* arXiv:2310.06474.
14. ✔ M. P. Miranda, M. S. Locatelli, V. Almeida, W. Meira Jr. *Cross-Lingual Transfer and Shared
    Geometry of Deception Probes in LLMs.* MRL 2026.
15. ✔ L. Resck, J. Sun, Q. Wang, I. Augenstein, A. Korhonen. *The Reliance Hypothesis.*
    arXiv:2610.22841.
16. ✔ A. Oppong et al. *The Illusion of Cross-Lingual Safety in Low-Resource Languages.*
    arXiv:2608.11146.
17. S. Singh et al. *Global MMLU.* arXiv:2412.03304.
18. NLLB Team. *No Language Left Behind.* arXiv:2207.04672.
19. ✔ S. Sadhu, A. Sengupta, V. K. Sankarapu, P. Seth. *What Do Compliance Detectors Read? An Audit
    of Activation Probes and Guard Models.* arXiv:2608.16852.
20. ✔ D. Yoo, N. Rozen, E. Harris. *The Assistant Persona Differs Across Languages in Activation
    Space.* arXiv:2611.27504.
21. ✔ A. Paganelli, S. Civelli, P. Bernardelle, G. Demartini. *Cross-lingual Calibration of
    Pre-Generation Success Probes for Multilingual LLM Routing.* arXiv:2610.06216.
22. ✔ S. R. Angdembay, D. Aryal, N. Rahimi. *Two Regimes of Chain-of-Thought Unfaithfulness:
    Metric-Based Detection Fails Where Models Are Wrong.* arXiv:2607.23458.
23. M. Mirtaheri, M. Belkin. *Catching Rationalization in the Act.* arXiv:2603.17199 (cited via
    [22]; verify).
