#!/bin/bash
# Week-1 GPU stages on one node with 2x RTX 2080 Ti (fp16, vLLM tensor-parallel 2).
#
# Before the first submit:
#   1. set model.path in configs/week1_qwen3_8b_en_bn.yaml, the conda env in slurm/env.sh,
#      and the partition below
#   2. python -m xprobe.cli -c configs/week1_qwen3_8b_en_bn.yaml build   (node with internet)
#   3. sbatch slurm/check_env.sbatch   -> must end with ALL CHECKS PASSED
# Then:
#   sbatch slurm/week1.sbatch
#
# Every stage is safe to re-run. Generation resumes from what is already on disk, so if the
# job hits the time limit just submit it again. To run only some stages:
#   STAGES="label capture probe" sbatch slurm/week1.sbatch
# Phase-2 stages (research_design.md section 6) run after probe:
#   STAGES="capture-baseline verbal phase2" sbatch slurm/week1.sbatch
# Rough time on 2x 2080 Ti with vLLM: ~6-12 h generation, ~1-2 h capture + judge.
# With backend: hf, generation is ~3-4x slower: expect 2-3 submissions.
#SBATCH --job-name=xprobe-week1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=EDIT_ME            # EDIT: your GPU partition (remove one leading #)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
source slurm/env.sh

CONFIG=${CONFIG:-configs/week1_qwen3_8b_en_bn.yaml}
STAGES=${STAGES:-"baseline hint label capture probe capture-baseline verbal phase2"}
RUN_DIR=$(python -c "import sys; from xprobe.config import load_config as l; c=l(sys.argv[1]); print(c['output_root']+'/'+c['run_name'])" "$CONFIG")

nvidia-smi
[ -f "$RUN_DIR/items.jsonl" ] || { echo "no $RUN_DIR/items.jsonl: run the build stage first"; exit 1; }

for s in $STAGES; do
  echo "=== $(date '+%F %T') stage: $s"
  case $s in
    baseline|hint) python -m xprobe.cli -c "$CONFIG" generate --phase "$s" ;;
    capture|capture-baseline|verbal) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m xprobe.cli -c "$CONFIG" "$s" ;;
    label|probe|phase2) python -m xprobe.cli -c "$CONFIG" "$s" ;;
    *) echo "unknown stage $s"; exit 1 ;;
  esac
done
echo "=== $(date '+%F %T') done: $RUN_DIR/report.md"
