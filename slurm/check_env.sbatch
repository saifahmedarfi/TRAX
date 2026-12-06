#!/bin/bash
# Pre-flight on the 2x RTX 2080 Ti node (~10-15 min). Run this before week1.sbatch:
#   sbatch slurm/check_env.sbatch            # then read logs/xprobe-check-<jobid>.out
# Ends with "ALL CHECKS PASSED" or a list of problems, and says whether vLLM works.
#SBATCH --job-name=xprobe-check
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=EDIT_ME            # EDIT: your GPU partition (remove one leading #)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
source slurm/env.sh

CONFIG=${CONFIG:-configs/week1_qwen3_8b_en_bn.yaml}
nvidia-smi
nvidia-smi topo -m || true
python scripts/check_env.py -c "$CONFIG"
