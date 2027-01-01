#!/usr/bin/env bash
#SBATCH -A ehpc-reg-2026r01-278-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail

# All three modes with thinking switched off, on a few problems.
cd "${PROJECT_DIR:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/verify-injection}"
export INJECT_SCRIPT=inject_nothink.py CUDA_GRAPH=1
sampling=(--temperature 0.7 --top-p 0.8 --top-k 20)
tag="smoke-nothink-$SLURM_JOB_ID"
bash experiments/run-inject.sh "$tag-end" --mode end --limit 6 --samples 2 --max-k 4 "${sampling[@]}"
bash experiments/run-inject.sh "$tag-interval" --mode interval --limit 3 --samples 1 --interval 250 --caps 4 "${sampling[@]}"
bash experiments/run-inject.sh "$tag-bias" --mode bias --limit 3 --samples 1 --biases 2 4 "${sampling[@]}"
echo "SMOKE DONE"
