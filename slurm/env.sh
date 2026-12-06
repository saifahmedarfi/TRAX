# Shared environment for the 2x RTX 2080 Ti jobs. Sourced by the .sbatch files.

# EDIT: activate the environment that has requirements.txt (+ vllm) installed
source ~/miniconda3/etc/profile.d/conda.sh && conda activate xprobe

export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}          # models are local on the cluster
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export VLLM_WORKER_MULTIPROC_METHOD=spawn          # TP=2 workers under SLURM: avoid fork + CUDA
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

# GeForce cards over PCIe: if vLLM or NCCL hangs at "init distributed" / first all-reduce,
# uncomment this (P2P is often disabled or broken on consumer boards; NCCL then goes via host).
# export NCCL_P2P_DISABLE=1
# export NCCL_DEBUG=WARN
