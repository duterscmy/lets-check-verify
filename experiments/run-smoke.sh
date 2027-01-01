#!/usr/bin/env bash
#SBATCH -A ehpc-reg-2026r01-278-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail

# All three modes on a few problems, to check the plumbing before the real runs.
cd "${PROJECT_DIR:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/verify-injection}"
tag="smoke-$SLURM_JOB_ID"
[[ "${SKIP_END:-0}" == 1 ]] || bash experiments/run-inject.sh "$tag-end" --mode end --limit 6 --samples 2 --max-k 4
bash experiments/run-inject.sh "$tag-interval" --mode interval --limit 3 --samples 1 --caps 4
bash experiments/run-inject.sh "$tag-bias" --mode bias --limit 3 --samples 1 --phrases check wait --biases 2 4
echo "SMOKE DONE"
