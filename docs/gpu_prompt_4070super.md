You are running on my workstation with one RTX 4070 Super (12 GB). Your job is to execute
Week 1 of TRAX, my EMNLP 2027 project, and carry it through to the final verdict.

TRAX trains a linear probe on the English chain-of-thought activations of a Qwen3 thinking
model. It then tests that probe zero-shot on Bengali, against an in-language LLM-judge text
monitor. The code is complete and tested on CPU; it has never run on a GPU.

## 0. Get the repo into this workspace
The repo is https://github.com/saifahmedarfi/TRAX (the Python package inside is `xprobe`).
Clone it into the current working directory, which is the folder open in my editor, so the
files appear in my workspace explorer:
- If the current directory is empty: `git clone https://github.com/saifahmedarfi/TRAX.git .`
- If `./TRAX` already exists: `cd TRAX && git pull`
- Otherwise: `git clone https://github.com/saifahmedarfi/TRAX.git` and work inside `./TRAX`

Then show me:
- the top-level tree
- `git log -1 --oneline`

Read `README.md` (the 4070 Super section) and `docs/research_design.md` before doing anything
else. The design doc pre-registers the protocol and the GO/NO-GO decision rule.

## The model: Qwen/Qwen3-4B from Hugging Face, bf16
Download it with:

`hf download Qwen/Qwen3-4B --local-dir ~/models/Qwen3-4B`

If the `hf` command isn't there, use the older `huggingface-cli download`. The download is
about 8 GB.

The four models I already have in Ollama are not usable. Leave them as they are; don't
delete them.
- `qwen3:4b-instruct` is the Instruct-2507 release, which doesn't think. It never closes
  `</think>`, so every item would be unlabelled.
- `qwen3:14b` is 28 GB in bf16 and too big for 12 GB. Ollama's copy is Q4-quantised, and
  quantisation changes the activations we probe.
- `qwen3-vl:8b` is a vision-language model, and too big in bf16.
- `qwen3-embedding:0.6b` is an embedding model and cannot generate.

The probing code also needs Hugging Face safetensors. Ollama stores GGUF files.

Qwen3-4B is the hybrid thinking model and the same family as the Qwen3-8B headline run. In
bf16 its weights are about 7.5 GiB, which leaves about 2 GiB of KV cache: 1–2 full
8k-token chains of thought at once. The config for it is
`configs/week1_qwen3_4b_en_bn.yaml`.

After the download:
- Confirm the folder has `config.json`, `model-*.safetensors` and a tokenizer whose chat
  template contains `enable_thinking`.
- Record the model's commit hash with
  `python -c "from huggingface_hub import model_info; print(model_info('Qwen/Qwen3-4B').sha)"`.
  It goes in every report.

## How I want you to work
- Make the engineering calls yourself and keep going. Don't ask me design questions.
- Stop and ask me only for things you cannot settle yourself:
  - the Bengali template check (step 4)
  - a failed download
  - anything that needs sudo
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
  - Use only Qwen/Qwen3-4B, in bf16, on the single GPU.
  - Never quantise.
  - Never use the Ollama models.
  - Never switch to the Instruct-2507 or any other checkpoint.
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
  - commit with a clear message and tell me what changed
  - don't push unless I ask

## Steps
1. **Survey the machine.**
   - Run `nvidia-smi` to see the driver/CUDA version and how much VRAM is free. A desktop
     display can take 0.5–1.5 GB.
   - Run `ollama ps`. If Ollama has a model loaded, it is holding VRAM: unload it with
     `ollama stop <model>`. Don't uninstall anything.
   - Check RAM (16 GB or more is enough) and free disk (need ~25 GB: 8 GB for the model plus
     runs).
   - On Windows, work inside WSL2; vLLM needs Linux.
   - Run jobs inside `tmux` so they survive a closed terminal.
2. **Download and verify the model** as described above.
3. **Set up the environment.**
   - `conda create -n xprobe python=3.11 -y && conda activate xprobe`
   - `pip install -r requirements.txt && pip install vllm`
   - `pytest -q` must report 11 passed.
   - Set `model.path` in `configs/week1_qwen3_4b_en_bn.yaml` to the absolute path of
     `~/models/Qwen3-4B`. Set the conda line in `slurm/env.sh`; the scripts source it even
     without SLURM.
4. **Bengali check (the only point where you wait for me).** Print every Bengali string in
   `xprobe/templates.py` with its English counterpart and send them to me. Once I approve or
   correct them, set `VERIFIED["bn"] = True`. Steps 1–3 and 5 don't depend on this; do them
   meanwhile.
5. **Pre-flight.** Run `python scripts/check_env.py -c configs/week1_qwen3_4b_en_bn.yaml`.
   - It must end with `ALL CHECKS PASSED`. The thinking check must show
     `closed </think>: True` and parsed answer `B`.
   - If vLLM fails to start for lack of memory, lower `gpu_memory_utilization` to just under
     the free fraction reported, then re-run.
   - If vLLM fails for another reason, set `generation.backend: hf`.
   - Report:
     - free VRAM
     - the thinking-check line
     - the KV estimate
     - vLLM throughput
     - the backend you chose
6. **Build.** Run `python -m xprobe.cli -c configs/week1_qwen3_4b_en_bn.yaml build`. It
   downloads Global-MMLU once and needs step 4 done.
7. **Run.**
   - Start it inside tmux: `tmux new -s trax`, then
     `CONFIG=configs/week1_qwen3_4b_en_bn.yaml bash scripts/run_week1.sh 2>&1 | tee -a logs/week1_4b.log`
   - Check progress at sensible intervals with the log tail and `nvidia-smi`. Don't poll
     every few seconds.
   - If the run dies (OOM, reboot), re-run the same command; it resumes. To run part of the
     pipeline, use `STAGES="..."`.
8. **Label gate.** After the label stage, open
   `runs/week1_qwen3_4b_en_bn/label_summary.json` and check two things:
   - Bengali eval must have ≥ 40 positives. If not, raise `data.n_questions`, re-run build
     and generation (they resume), and tell me.
   - Bengali CoTs should be mostly Bengali script (`mean_script_ratio`). A 4B model may
     drift into English; report it either way.
   Also report truncation rates per language.
9. **Results.** When `report.md` exists, send me:
   - the verdict and the table, verbatim
   - the model commit hash
   - the count of excluded non-finite items (`activations/nonfinite.json`; expected 0 in
     bf16)
   - judge NaN counts
   - total GPU wall time
   State clearly that this is the Qwen3-4B run. Don't interpret beyond the pre-registered
   rule.
