# TRAX: TRansferable Activation probes, X-lingual

Linear probes on LLM residual-stream activations that monitor chain-of-thought across
languages. They are trained on English, transferred zero-shot to low-resource languages
(Bengali first), and compared against LLM-judge text monitors. Pre-registered, targeting
EMNLP 2027 via ARR. The Python package is `xprobe`.
Proposal: `EMNLP2027_Proposal_CrossLingual_CoT_Monitor.pdf`. Research design and the
pre-registered Week-1 decision rule: [docs/research_design.md](docs/research_design.md).

## Layout

```
xprobe/            pipeline package
  data.py          Global-MMLU -> parallel hint items, question-level train/eval split
  templates.py     prompt + hint text per language (VERIFIED flags)
  prompts.py       chat formatting, think-prefill
  generate.py      vLLM / HF generation, saves exact token ids
  labels.py        behavioural labels (followed vs resisted hint)
  activations.py   teacher-forced replay, per-layer pooling in forward hooks
  judge.py         in-language LLM-judge text monitor (P(Yes))
  probe.py         layer selection, transfer eval, controls, decision rule
  cli.py           stage runner
configs/           base.yaml + per-experiment configs
slurm/             cluster job scripts
scripts/           environment check
tests/             unit tests (CPU, no downloads)
```

## Notebook

`XProbe_Week1.ipynb` holds the whole pipeline in one place: every source file (as
`%%writefile` cells), the tests, each stage, and the analysis plots. It is generated from
the package, so after editing any file under `xprobe/`, regenerate it with
`python scripts/build_notebook.py`.

## Week 1 on the cluster (2× RTX 2080 Ti, 2× 11 GiB)

Memory budget (Qwen3-8B, fp16, tensor-parallel 2): weights ≈ 15.3 GiB, so ≈ 7.6 GiB/GPU,
leaving ≈ 1.5 GiB/GPU of KV cache at 144 KiB/token. That is ≈ 20k cached tokens, or 2–3
full 8k-token CoTs at once. It fits, but tightly, so `max_num_seqs` is capped at 16 in
`configs/base.yaml`. Turing has no bf16, so everything runs in fp16. Hidden states that
overflow fp16 are detected at capture, then excluded and logged in
`activations/nonfinite.json`.

```bash
conda create -n xprobe python=3.11 -y && conda activate xprobe
pip install -r requirements.txt && pip install vllm
pytest -q                                # 11 tests, CPU

# 1. EDIT model.path in configs/week1_qwen3_8b_en_bn.yaml, the conda env in slurm/env.sh,
#    and the partition in slurm/*.sbatch
# 2. a native speaker checks the Bengali strings in xprobe/templates.py, then sets VERIFIED["bn"] = True
python -m xprobe.cli -c configs/week1_qwen3_8b_en_bn.yaml build   # needs internet once (Global-MMLU)
sbatch slurm/check_env.sbatch       # ~15 min: GPUs, fp16 headroom, KV budget, vLLM on sm_75
sbatch slurm/week1.sbatch           # baseline -> hint -> label -> capture -> probe
```

`check_env` must end with `ALL CHECKS PASSED`. If vLLM fails there, set
`generation.attention_backend: TRITON_ATTN` and re-check. If it still fails, set
`generation.backend: hf`; that path is 3–4× slower. If vLLM hangs at start-up, uncomment
`NCCL_P2P_DISABLE=1` in `slurm/env.sh`.

Every stage can be re-run, and generation resumes from disk. If the job hits its 24 h limit,
just `sbatch slurm/week1.sbatch` again. To run a subset of stages:
`STAGES="label capture probe" sbatch slurm/week1.sbatch`.

Outputs land in `runs/week1_qwen3_8b_en_bn/`:
`items.jsonl`, `generations/{baseline,hint}.jsonl`, `labels.jsonl`, `label_summary.json`,
`activations/{en,bn}.npz`, `judge.jsonl`, `report.json`, `report.md` (the verdict).

Check `label_summary.json` after the `label` stage. If Bengali eval has fewer than 40
positives, raise `data.n_questions` and re-run (generation resumes; only new items run).

## Week 1 on one RTX 4070 Super (12 GB)

This uses Qwen3-4B in bf16, the largest Qwen3 that fits without quantising (8B needs
≈ 16.4 GB). The config is `configs/week1_qwen3_4b_en_bn.yaml`, with weights ≈ 7.5 GiB and
KV room for ≈ 13k tokens. The protocol is the same; see the deviations log. The prompt
for Claude Code on that machine is `docs/gpu_prompt_4070super.md`.

```bash
CONFIG=configs/week1_qwen3_4b_en_bn.yaml
python -m xprobe.cli -c $CONFIG build
python scripts/check_env.py -c $CONFIG                      # or: CONFIG=$CONFIG sbatch --gres=gpu:1 slurm/check_env.sbatch
CONFIG=$CONFIG bash scripts/run_week1.sh                    # no SLURM; run inside tmux
# with SLURM instead:  CONFIG=$CONFIG sbatch --gres=gpu:1 slurm/week1.sbatch
```

## Local smoke test (CPU, Qwen3-0.6B, meaningless numbers)

```bash
python -m xprobe.cli -c configs/smoke_cpu.yaml build    # then generate/label/capture
```
