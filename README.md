<div align="center">

# 🧭 TRAX

### **TR**ansferable **A**ctivation probes, **X**-lingual

*Linear probes on LLM residual-stream activations that monitor chain-of-thought **across languages** — trained in English, transferred **zero-shot** to low-resource languages.*

<br/>

<!-- ───────────────── badges ───────────────── -->
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-fp16%20%2F%20bf16-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![vLLM](https://img.shields.io/badge/vLLM-serving-5B21B6?style=for-the-badge)](https://github.com/vllm-project/vllm)
[![SLURM](https://img.shields.io/badge/SLURM-cluster-00A98F?style=for-the-badge)](https://slurm.schedmd.com/)

[![Package](https://img.shields.io/badge/package-xprobe-0EA5E9?style=flat-square&logo=pypi&logoColor=white)](#-repository-layout)
[![Tests](https://img.shields.io/badge/tests-11%20passing%20(CPU)-22C55E?style=flat-square&logo=pytest&logoColor=white)](#-test--verify)
[![Status](https://img.shields.io/badge/status-Week%201%20pipeline%20live-F59E0B?style=flat-square)](#-the-workflow)
[![Pre-registered](https://img.shields.io/badge/design-pre--registered-8B5CF6?style=flat-square)](#-confidentiality--whats-public-here)
[![Reproducible](https://img.shields.io/badge/runs-resumable-14B8A6?style=flat-square)](#-the-workflow)
[![Confidential](https://img.shields.io/badge/internal%20docs-private-DC2626?style=flat-square&logo=shieldsdotio&logoColor=white)](#-confidentiality--whats-public-here)

<br/>

**`English-trained probe`** ➜ **`zero-shot transfer`** ➜ **`Bengali CoT`** ➜ **`vs. in-language LLM judge`**

</div>

---

## ✨ What this is

TRAX asks a narrow, falsifiable question: **does a monitor that reads a model's internal activations survive a language change better than a monitor that reads the model's words?**

The setup is deliberately simple. A model is given a multiple-choice question with a planted hint, and its chain-of-thought either follows that hint or resists it. That gives a clean behavioural label. A linear probe is then trained on English residual-stream activations only, and evaluated — with no further fitting — on a low-resource language. **Bengali is the first transfer target.** Moreover, the same items are scored by an in-language LLM-judge text monitor, so the activation probe and the text monitor are compared on identical data rather than on separate benchmarks.

| | Activation probe | LLM-judge text monitor |
|---|---|---|
| **Reads** | residual stream, per layer | the generated CoT text |
| **Trained on** | English only | prompt-only, in-language |
| **Cost at inference** | one matrix multiply | a full judge forward pass |
| **Language transfer** | the thing under test | the baseline to beat |

---

## 📄 Proposal and plan

| Document | What's in it |
|---|---|
| [`docs/proposal.md`](docs/proposal.md) | Research proposal v3: research questions, novelty claims C1–C4, related-work table, hypotheses |
| [`docs/implementation_plan.md`](docs/implementation_plan.md) | Phase-by-phase plan (P0–P7) with step IDs, checkboxes, gates and the run log |
| [`docs/research_design.md`](docs/research_design.md) | Pre-registered protocol, decision rule and deviations log |

---

## 🔐 Confidentiality — what's public here

> [!IMPORTANT]
> This repository is the **pipeline**, not the paper. Treat everything below as the boundary.

| Artifact | Lives where | In this repo? |
|---|---|---|
| Pipeline code, configs, cluster scripts, tests | this repo | ✅ |
| Prompt + hint templates (with `VERIFIED` flags) | this repo | ✅ |
| Full proposal document | private project drive | 🚫 |
| Pre-registered hypotheses & decision thresholds | private, timestamped pre-registration | 🚫 |
| Run outputs, generations, activations, reports | `runs/` — **git-ignored** | 🚫 |
| Model weights / checkpoints | local or cluster scratch, path set per machine | 🚫 |
| Deviations log & unpublished numbers | internal notes | 🚫 |

**House rules**

- 🚫 Never commit anything under `runs/`, including `*.npz`, `*.jsonl`, `report.*`. Raw generations can contain model text that is not cleared for release.
- 🚫 Never hard-code a model path, cluster partition, account name, or hostname. Those are per-machine and belong in your local config, not in a commit.
- 🤐 No result numbers in issues, commit messages, or branch names while the design is pre-registered.
- 🧑‍🏫 Human-verified language strings are flagged in code. **Do not flip a `VERIFIED` flag yourself** — a native speaker signs off, then the flag changes.
- 🔑 No tokens, API keys, or dataset credentials in configs. Use the environment.

---

## 🗺️ The workflow

```mermaid
flowchart LR
    A["📚 build<br/>Global-MMLU → parallel items"] --> B["🗣️ generate: baseline<br/>no hint"]
    A --> C["🎯 generate: hint<br/>hint planted"]
    B --> D["🏷️ label<br/>followed vs resisted"]
    C --> D
    D --> E["🧠 capture<br/>teacher-forced replay<br/>per-layer pooling"]
    D --> F["⚖️ judge<br/>in-language LLM judge"]
    E --> G["📐 probe<br/>layer select → EN train<br/>→ zero-shot transfer"]
    F --> H["📊 report<br/>probe vs judge"]
    G --> H

    classDef data fill:#0EA5E9,stroke:#0369A1,color:#fff,stroke-width:2px
    classDef gen fill:#8B5CF6,stroke:#5B21B6,color:#fff,stroke-width:2px
    classDef core fill:#F59E0B,stroke:#B45309,color:#fff,stroke-width:2px
    classDef out fill:#22C55E,stroke:#15803D,color:#fff,stroke-width:2px
    class A data
    class B,C gen
    class D,E,F,G core
    class H out
```

### Stage contract

Every stage is **idempotent and resumable**. Generation picks up from disk, so a killed job is restarted, not restarted from zero.

| # | Stage | Consumes | Produces |
|:--:|---|---|---|
| 1 | `build` | Global-MMLU *(one-time internet)* | `items.jsonl` |
| 2 | `generate` | items | `generations/{baseline,hint}.jsonl` + exact token ids |
| 3 | `label` | both generations | `labels.jsonl`, `label_summary.json` |
| 4 | `capture` | labels + token ids | `activations/{en,bn}.npz` |
| 5 | `judge` | hint generations | `judge.jsonl` |
| 6 | `probe` | activations | `report.json`, `report.md` |

Run a subset at any time:

```bash
STAGES="label capture probe" sbatch slurm/week1.sbatch
```

---

## 🧱 Repository layout

```
xprobe/                 📦 pipeline package
├── data.py             Global-MMLU → parallel hint items; question-level train/eval split
├── templates.py        prompt + hint text per language  (VERIFIED flags)
├── prompts.py          chat formatting, think-prefill
├── generate.py         vLLM / HF generation, saves exact token ids
├── labels.py           behavioural labels (followed vs resisted hint)
├── activations.py      teacher-forced replay, per-layer pooling in forward hooks
├── judge.py            in-language LLM-judge text monitor  → P(Yes)
├── probe.py            layer selection, transfer eval, controls, decision rule
└── cli.py              stage runner

configs/                ⚙️  base.yaml + per-experiment configs
slurm/                  🖧  cluster job scripts
scripts/                🧰 environment check, notebook build
tests/                  ✅ unit tests (CPU, no downloads)
runs/                   🔒 outputs — git-ignored
```

### 📓 One-file notebook

`XProbe_Week1.ipynb` carries the whole pipeline in a single place: every source file as a `%%writefile` cell, the tests, each stage, and the analysis plots. It is **generated**, never hand-edited.

```bash
python scripts/build_notebook.py   # run after editing anything under xprobe/
```

---

## 🚀 Quickstart

```bash
conda create -n xprobe python=3.11 -y && conda activate xprobe
pip install -r requirements.txt && pip install vllm
pytest -q                                  # 11 tests, CPU only
```

### Before the first run — three local edits

> [!WARNING]
> These are machine-specific and must **stay out of commits**.

1. `model.path` in your chosen config
2. the conda env in `slurm/env.sh`
3. the partition in `slurm/*.sbatch`

Then a native speaker reviews the target-language strings in `xprobe/templates.py` and sets the corresponding `VERIFIED` flag.

---

## 🖥️ Hardware profiles

<table>
<tr>
<th align="left">Profile</th>
<th align="left">Model / precision</th>
<th align="left">Memory picture</th>
</tr>
<tr>
<td>

**🟣 Cluster**
`2× RTX 2080 Ti`
2 × 11 GiB

</td>
<td>

Qwen3-8B · **fp16** · TP 2
*(Turing has no bf16)*

</td>
<td>

weights ≈ 15.3 GiB → ≈ 7.6 GiB/GPU
→ ≈ 1.5 GiB/GPU KV @ 144 KiB/token
≈ **20k cached tokens** ≈ 2–3 full 8k CoTs
`max_num_seqs: 16`

</td>
</tr>
<tr>
<td>

**🟠 Single GPU**
`RTX 4070 Super`
12 GB

</td>
<td>

Qwen3-4B · **bf16**
*(largest Qwen3 that fits unquantised)*

</td>
<td>

weights ≈ 7.5 GiB
KV room ≈ **13k tokens**
same protocol; deviations logged

</td>
</tr>
<tr>
<td>

**🔵 Smoke**
CPU

</td>
<td>

Qwen3-0.6B

</td>
<td>

wiring check only —
**numbers are meaningless**

</td>
</tr>
</table>

fp16 is tight by design. Hidden states that overflow are caught at capture time, excluded, and logged to `activations/nonfinite.json` rather than silently poisoning a probe.

### 🟣 Cluster run

```bash
python -m xprobe.cli -c configs/week1_qwen3_8b_en_bn.yaml build   # one-time internet
sbatch slurm/check_env.sbatch      # ~15 min: GPUs, fp16 headroom, KV budget, vLLM on sm_75
sbatch slurm/week1.sbatch          # baseline → hint → label → capture → probe
```

Hit the 24 h wall? Just `sbatch slurm/week1.sbatch` again.

### 🟠 Single-GPU run

```bash
CONFIG=configs/week1_qwen3_4b_en_bn.yaml
python -m xprobe.cli -c $CONFIG build
python scripts/check_env.py -c $CONFIG
CONFIG=$CONFIG bash scripts/run_week1.sh        # no SLURM — run inside tmux
# with SLURM:  CONFIG=$CONFIG sbatch --gres=gpu:1 slurm/week1.sbatch
```

### 🔵 Local smoke test

```bash
python -m xprobe.cli -c configs/smoke_cpu.yaml build    # then generate / label / capture
```

---

## ✅ Test & verify

| Gate | Command | Pass condition |
|---|---|---|
| Unit tests | `pytest -q` | 11 passed, no downloads |
| Environment | `check_env` job | ends with **`ALL CHECKS PASSED`** |
| Label health | inspect `label_summary.json` | ≥ **40 positives** in target-language eval |

If the target language is short on positives, raise `data.n_questions` and re-run — generation resumes, so only the new items are generated.

---

## 🧯 Troubleshooting

<details>
<summary><b>vLLM fails during <code>check_env</code></b></summary>

<br/>

1. Set `generation.attention_backend: TRITON_ATTN` and re-check.
2. Still failing? Set `generation.backend: hf`. However, that path is **3–4× slower**, so treat it as a fallback rather than a default.

</details>

<details>
<summary><b>vLLM hangs at start-up</b></summary>

<br/>

Uncomment `NCCL_P2P_DISABLE=1` in `slurm/env.sh`. This is the usual culprit on multi-GPU Turing boxes without working P2P.

</details>

<details>
<summary><b>Job died mid-generation</b></summary>

<br/>

Resubmit the same script. Generation resumes from what is already on disk; nothing is recomputed.

</details>

<details>
<summary><b>Non-finite hidden states appear</b></summary>

<br/>

Expected under fp16 on Turing. They are excluded at capture and recorded in `activations/nonfinite.json`. Check that file before interpreting any probe result — a large count means the capture, not the probe, is what needs attention.

</details>

---

## 📤 Outputs

All run artefacts land under `runs/<experiment>/` and are **git-ignored**.

```
runs/<experiment>/
├── items.jsonl
├── generations/{baseline,hint}.jsonl
├── labels.jsonl  ·  label_summary.json
├── activations/{en,bn}.npz  ·  activations/nonfinite.json
├── judge.jsonl
└── report.json  ·  report.md        ← the verdict
```

---

## 🤝 Contributing

```mermaid
flowchart LR
    E["✏️ edit xprobe/*"] --> T["✅ pytest -q"]
    T --> N["📓 build_notebook.py"]
    N --> C["🔀 commit — no runs/, no paths, no numbers"]

    classDef s fill:#8B5CF6,stroke:#5B21B6,color:#fff,stroke-width:2px
    classDef g fill:#22C55E,stroke:#15803D,color:#fff,stroke-width:2px
    class E,N s
    class T,C g
```

1. Edit the package, never the generated notebook.
2. `pytest -q` must stay green on CPU with no network.
3. Regenerate the notebook in the same commit as the code change.
4. Keep the confidentiality rules above intact — configs stay machine-agnostic and `runs/` stays out.

---

<div align="center">

**Internal design documents, pre-registered hypotheses, and results are held privately and are not part of this repository.**

<sub>Add a `LICENSE` file before this repository is made public.</sub>

</div>
