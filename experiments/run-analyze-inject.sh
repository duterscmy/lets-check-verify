#!/usr/bin/env bash
#SBATCH -A ehpc-reg-2026r01-278-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail

# Summaries of all injection runs. No GPU work; the grader needs the research environment.
# OUT_DIR: where the summary JSON files go.
cd "${PROJECT_DIR:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/verify-injection}"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
export PYTHONPATH="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}/slime-upstream:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
out="${OUT_DIR:-results}"
shopt -s nullglob
run() {  # name, flags, files...
  local name="$1" flags="$2"; shift 2
  (( $# )) || { echo "no files for $name"; return 0; }
  python experiments/analyze_inject.py $flags --output-json "$out/$name.json" --raw "$@"
}
run inject_think_aime_amc "" raw/q3-1.7b-end-s*.jsonl.gz raw/q3-1.7b-interval-s*.jsonl.gz
run inject_nothink_aime_amc --no-think raw/q3-1.7b-nothink-end-s*.jsonl.gz raw/q3-1.7b-nothink-interval-s*.jsonl.gz
run inject_think_math500 "" raw/q3-1.7b-math500-end.jsonl.gz raw/q3-1.7b-math500-interval-c*.jsonl.gz
run inject_nothink_math500 --no-think raw/q3-1.7b-nothink-math500-end.jsonl.gz raw/q3-1.7b-nothink-math500-interval.jsonl.gz
echo "ANALYSIS DONE"
