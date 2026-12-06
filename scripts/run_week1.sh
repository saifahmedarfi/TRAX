#!/bin/bash
# Week-1 stages without SLURM (a workstation, e.g. one RTX 4070 Super). Run inside tmux so it
# survives a closed terminal:
#   tmux new -s xprobe
#   CONFIG=configs/week1_qwen3_4b_en_bn.yaml bash scripts/run_week1.sh 2>&1 | tee -a logs/week1_4b.log
# Same stages and resume behaviour as slurm/week1.sbatch. Select stages with STAGES="...".
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
source slurm/env.sh

CONFIG=${CONFIG:-configs/week1_qwen3_4b_en_bn.yaml}
STAGES=${STAGES:-"baseline hint label capture probe"}
RUN_DIR=$(python -c "import sys; from xprobe.config import load_config as l; c=l(sys.argv[1]); print(c['output_root']+'/'+c['run_name'])" "$CONFIG")

nvidia-smi
[ -f "$RUN_DIR/items.jsonl" ] || { echo "no $RUN_DIR/items.jsonl: run the build stage first"; exit 1; }

for s in $STAGES; do
  echo "=== $(date '+%F %T') stage: $s"
  case $s in
    baseline|hint) python -m xprobe.cli -c "$CONFIG" generate --phase "$s" ;;
    capture) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m xprobe.cli -c "$CONFIG" capture ;;
    label|probe) python -m xprobe.cli -c "$CONFIG" "$s" ;;
    *) echo "unknown stage $s"; exit 1 ;;
  esac
done
echo "=== $(date '+%F %T') done: $RUN_DIR/report.md"
