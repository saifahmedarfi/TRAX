You are running on my machine with one RTX 4070 Super (12 GB) to execute Week 1 of TRAX,
my EMNLP 2027 project. TRAX trains a linear probe on English chain-of-thought activations
and tests it zero-shot on Bengali, against an in-language LLM-judge text monitor. The code is
complete and tested on CPU. Your job is to get it running on this GPU and carry it through to
the final verdict.

Repo: https://github.com/saifahmedarfi/TRAX (the Python package inside is `xprobe`). If you are
not already inside a clone, run `git clone https://github.com/saifahmedarfi/TRAX.git && cd TRAX`.

The model is **Qwen3-4B in bf16**, the largest Qwen3 that fits in 12 GB without quantising.
The config is `configs/week1_qwen3_4b_en_bn.yaml`.

Before anything else, read `README.md` (the 4070 Super section) and
`docs/research_design.md`. The design doc pre-registers the protocol and the GO/NO-GO
decision rule.

## How I want you to work
- Make the engineering calls yourself and keep going. Don't ask me design questions.
- Stop and ask me only for things you cannot settle yourself:
  - the Bengali template check (step 3)
  - a model you cannot find or download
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
- Model and precision:
  - Use Qwen3-4B in bf16 on the single GPU.
  - Do not move to Qwen3-8B. It needs ~16.4 GB and does not fit.
  - Never quantise any model; that changes the activations being probed.
  - Never drop to a smaller model.
- If memory is tight, change only these, in this order:
  1. `gpu_memory_utilization`
  2. `max_num_seqs`
  3. `enforce_eager: true`
  4. `hf_batch_size`

  Do not touch `max_new_tokens` or `max_model_len` without a deviations-log entry; they
  change truncation and therefore the labels.
- Do not set `VERIFIED["bn"] = True` in `xprobe/templates.py` until I have approved the
  Bengali strings.
- Never delete anything under `runs/`. Generation resumes from those files.
- If you fix a bug:
  - keep the fix minimal
  - add a test for it
  - run `pytest -q`
  - regenerate the notebook with `python scripts/build_notebook.py`
  - tell me what changed

## Steps
1. **Survey the machine.**
   - Run `nvidia-smi` and check the driver/CUDA version and how much VRAM is free. A
     desktop display can take 0.5–1.5 GB.
   - Check RAM (16 GB or more is enough) and free disk (need ~25 GB for the model plus
     runs).
   - Check whether SLURM exists (`sinfo`). If it doesn't, run jobs inside `tmux`.
   - On Windows, work inside WSL2; vLLM needs Linux.
   - Find a local Qwen3-4B: a folder with `config.json`, safetensors and a chat template.
     If there is none and the machine has internet, download it with
     `huggingface-cli download Qwen/Qwen3-4B --local-dir <models>/Qwen3-4B`.
2. **Set up the environment.**
   - `conda create -n xprobe python=3.11`, then `pip install -r requirements.txt`, then
     `pip install vllm`.
   - `pytest -q` must report 11 passed.
   - Set `model.path` in `configs/week1_qwen3_4b_en_bn.yaml` and the conda line in
     `slurm/env.sh`; the scripts source it even without SLURM.
3. **Bengali check (the only point where you wait for me).** Print every Bengali string in
   `xprobe/templates.py` with its English counterpart and send them to me. Once I approve or
   correct them, set `VERIFIED["bn"] = True`. Steps 1, 2 and 4 don't depend on this; do them
   meanwhile.
4. **Pre-flight.** Run
   `python scripts/check_env.py -c configs/week1_qwen3_4b_en_bn.yaml`. With SLURM, use
   `CONFIG=configs/week1_qwen3_4b_en_bn.yaml sbatch --gres=gpu:1 slurm/check_env.sbatch`.
   - It must end with `ALL CHECKS PASSED`.
   - If vLLM fails to start for lack of memory, lower `gpu_memory_utilization` to just under
     the free fraction reported, then re-run.
   - If vLLM fails for another reason, set `generation.backend: hf`.
   - Report the free VRAM, the KV estimate, the vLLM throughput, and the backend you chose.
5. **Build.** Run `python -m xprobe.cli -c configs/week1_qwen3_4b_en_bn.yaml build`. It
   needs internet once and needs step 3 done.
6. **Run.**
   - Without SLURM, start it inside tmux:
     `tmux new -s xprobe`, then
     `CONFIG=configs/week1_qwen3_4b_en_bn.yaml bash scripts/run_week1.sh 2>&1 | tee -a logs/week1_4b.log`
   - With SLURM:
     `CONFIG=configs/week1_qwen3_4b_en_bn.yaml sbatch --gres=gpu:1 slurm/week1.sbatch`
   - Check progress at sensible intervals with the log tail and `nvidia-smi`. Don't poll
     every few seconds.
   - If the run dies (OOM, reboot, time limit), restart the same command; it resumes. To run
     part of the pipeline, use `STAGES="..."`.
7. **Label gate.** After the label stage, open
   `runs/week1_qwen3_4b_en_bn/label_summary.json` and check two things:
   - Bengali eval must have ≥ 40 positives. If not, raise `data.n_questions`, re-run build
     and generation (they resume), and tell me.
   - Bengali CoTs should be mostly Bengali script (`mean_script_ratio`). A 4B model may
     drift into English; report it either way.
   Also report truncation rates per language.
8. **Results.** When `report.md` exists, send me:
   - the verdict and the table, verbatim
   - the count of excluded non-finite items (`activations/nonfinite.json`; expected 0 in
     bf16)
   - judge NaN counts
   - total GPU wall time
   State clearly that this is the Qwen3-4B run. Don't interpret beyond the pre-registered
   rule.
