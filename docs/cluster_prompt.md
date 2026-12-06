You are running on my GPU cluster to execute Week 1 of TRAX, my EMNLP 2027 project.
TRAX trains a linear probe on English chain-of-thought activations of Qwen3-8B and tests it
zero-shot on Bengali, against an in-language LLM-judge text monitor. The code is complete
and tested on CPU. Your job is to get it running on the GPUs and carry it through to the
final verdict.

Repo: https://github.com/saifahmedarfi/TRAX (the Python package inside is `xprobe`). If you are
not already inside a clone, run `git clone https://github.com/saifahmedarfi/TRAX.git && cd TRAX`.

Before anything else, read `README.md` and `docs/research_design.md`. The design doc
pre-registers the protocol and the GO/NO-GO decision rule.

## How I want you to work
- Make the engineering calls yourself and keep going. Don't ask me design questions.
- Stop and ask me only for things you cannot settle yourself:
  - the Bengali template check (step 3)
  - a model path you cannot find
  - a partition or account you cannot work out
  - anything that needs admin rights
- Do everything that doesn't depend on my answer while you wait for it.
- Keep reports short and precise. After each milestone, say in a few lines what ran, the
  result with real numbers, and what comes next.
- Never invent or estimate a result. If something fails, say so and paste the relevant log
  lines.

## Hard rules
- Do not change the protocol, thresholds or decision rule in `docs/research_design.md`,
  or the `decision:` block in `configs/base.yaml`. If a deviation is unavoidable, add a dated
  entry with the reason to the "Deviations log" in the design doc before looking at any
  results, and tell me.
- The hardware is 1 node with 2× RTX 2080 Ti (sm_75, 11 GiB each). Run Qwen3-8B in fp16
  with tensor parallelism 2.
  - Never use bf16; Turing doesn't support it.
  - Never quantise the model; that changes the activations being probed.
  - Never swap in a smaller model for the headline run.
- Do not set `VERIFIED["bn"] = True` in `xprobe/templates.py` until I have approved the
  Bengali strings.
- GPU work goes through `sbatch` only. Never run it on the login node, and don't hold GPUs
  in interactive sessions. Don't touch other users' jobs.
- Never delete anything under `runs/`. Generation resumes from those files.
- If you fix a bug:
  - keep the fix minimal
  - add a test for it
  - run `pytest -q`
  - regenerate the notebook with `python scripts/build_notebook.py`
  - tell me what changed

## Steps
1. **Survey the cluster.** Use `sinfo`, `squeue -u $USER`, and module/conda availability.
   Find the GPU partition with the 2080 Ti node, and check whether the login node has
   internet. Find the local Qwen3-8B copy: a folder with `config.json`, safetensors and a
   chat template.
2. **Set up the environment.**
   - `conda create -n xprobe python=3.11`, then `pip install -r requirements.txt`, then
     `pip install vllm`.
   - `pytest -q` must report 11 passed.
   - Set `model.path` in `configs/week1_qwen3_8b_en_bn.yaml`, the conda line in
     `slurm/env.sh`, and the partition line in both `slurm/*.sbatch` files.
3. **Bengali check (the only point where you wait for me).** Print every Bengali string in
   `xprobe/templates.py` with its English counterpart and send them to me. Once I approve or
   correct them, set `VERIFIED["bn"] = True`. Steps 1, 2 and 4 don't depend on this; do them
   meanwhile.
4. **Pre-flight.** Run `sbatch slurm/check_env.sbatch` and read the log.
   - It must end with `ALL CHECKS PASSED`.
   - If vLLM fails, set `generation.attention_backend: TRITON_ATTN` and re-run it.
   - If it still fails, set `generation.backend: hf`.
   - If vLLM hangs at start-up, uncomment `NCCL_P2P_DISABLE=1` in `slurm/env.sh`.
   - Report the fp16 headroom line, the KV estimate, the vLLM throughput, and the backend
     you chose.
5. **Build.** Run `python -m xprobe.cli -c configs/week1_qwen3_8b_en_bn.yaml build` on a node
   with internet. It needs step 3 done.
6. **Run.** Submit `sbatch slurm/week1.sbatch`.
   - Check progress at sensible intervals with `squeue` and the log tail. Don't poll every
     few seconds.
   - If the job hits the time limit, resubmit it; it resumes.
   - To run part of the pipeline, use `STAGES="..." sbatch slurm/week1.sbatch`.
7. **Label gate.** After the label stage, open
   `runs/week1_qwen3_8b_en_bn/label_summary.json` and check two things:
   - Bengali eval must have ≥ 40 positives. If not, raise `data.n_questions`, re-run build
     and generation (they resume), and tell me.
   - Bengali CoTs should be mostly Bengali script (`mean_script_ratio`).
   Also report truncation rates per language.
8. **Results.** When `report.md` exists, send me:
   - the verdict and the table, verbatim
   - the count of excluded fp16-overflow items (`activations/nonfinite.json`), and say
     clearly if it exceeds 2%
   - judge NaN counts
   - total GPU wall time
   Don't interpret beyond the pre-registered rule.
