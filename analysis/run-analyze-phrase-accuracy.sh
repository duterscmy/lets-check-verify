#!/usr/bin/env bash
set -euo pipefail

# Pull the 32-answers-per-problem evaluation dumps of the main setting
# (Qwen3-1.7B student, Qwen3-4B teacher) back from Hugging Face and test whether
# reflection phrases go with correct answers within the same problem.
# No GPU use; it runs on a compute node because the dumps need the research
# environment.

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
PROJECT_DIR="${PROJECT_DIR:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/verify-injection}"
SLIME_DIR="${SLIME_DIR:-$OPSA_ROOT/slime-upstream}"
MEGATRON_DIR="${MEGATRON_DIR:-$OPSA_ROOT/Megatron-LM}"
SGLANG_DIR="${SGLANG_DIR:-$OPSA_ROOT/sglang}"
RESULTS="${RESULTS:-$OPSA_ROOT/results}"
OUTPUT_JSON="${OUTPUT_JSON:-$PROJECT_DIR/results/phrase_accuracy_main_setting.json}"

export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR:$SGLANG_DIR/python:${PYTHONPATH:-}"

# model name = file in the results repo [: evaluation length cap]
DUMPS=(
  "bernoulli-scale-matched-step39=qwen3-1.7b-4b-bernoulli-alltoken-gradnorm-matched-step39-eval32768/aime-pair/rollout_data/eval_0.pt"
  "bernoulli-scale-matched-step39=qwen3-1.7b-4b-bernoulli-alltoken-gradnorm-matched-step39-eval32768/hmmt-amc-pair/rollout_data/eval_0.pt"
  "bernoulli-step39-cap38912=qwen3-1.7b-opd-bernoulli-s1234-step39-maxlen38912/aime24/rollout_data/eval_0.pt:38912"
  "bernoulli-step39-cap38912=qwen3-1.7b-opd-bernoulli-s1234-step39-maxlen38912/aime25/rollout_data/eval_0.pt:38912"
  "bernoulli-step39-cap38912=qwen3-1.7b-opd-bernoulli-s1234-step39-maxlen38912/hmmt25/rollout_data/eval_0.pt:38912"
  "bernoulli-step39-cap38912=qwen3-1.7b-opd-bernoulli-s1234-step39-maxlen38912/amc23/rollout_data/eval_0.pt:38912"
  "balanced-bernoulli-step39=qwen3-1.7b-4b-balanced-bernoulli-a0.5-b10-w5-step39-expanded-32768/remaining32/rollout_data/eval_0.pt"
  "poweropd-1500step=qwen3-1.7b-4b-poweropd-a5-paper1500-step1499-eval32768/aime-pair/rollout_data/eval_0.pt"
  "poweropd-1500step=qwen3-1.7b-4b-poweropd-a5-paper1500-step1499-eval32768/hmmt-amc-pair/rollout_data/eval_0.pt"
  "poweropd-step59=qwen3-1.7b-4b-poweropd-a5-step59-eval32768/aime-pair/rollout_data/eval_0.pt"
  "poweropd-step59=qwen3-1.7b-4b-poweropd-a5-step59-eval32768/hmmt-amc-pair/rollout_data/eval_0.pt"
  "poweropd-update-matched-step119=qwen3-1.7b-4b-poweropd-a5-update-matched-step119-eval32768/aime-pair/rollout_data/eval_0.pt"
  "poweropd-update-matched-step119=qwen3-1.7b-4b-poweropd-a5-update-matched-step119-eval32768/hmmt-amc-pair/rollout_data/eval_0.pt"
  "hybrid-step79=qwen3-1.7b-4b-hybrid-p0p5-step79-eval32768/aime-pair/rollout_data/eval_0.pt"
  "hybrid-step79=qwen3-1.7b-4b-hybrid-p0p5-step79-eval32768/hmmt-amc-pair/rollout_data/eval_0.pt"
  "sure-step39=qwen3-1.7b-4b-sure-a1-step39-aime24-a32/rollout_data/eval_0.pt"
  "sure-step179=qwen3-1.7b-4b-sure-a1-step179-aime24-a32/rollout_data/eval_0.pt"
  "sure-step139=qwen3-1.7b-4b-sure-a1-step139-expanded-32768/remaining32/rollout_data/eval_0.pt"
  "topk-forward-step79=qwen3-1.7b-opd-topk-forward-kl-k32-all-200-s1234-best-expanded-rollouts/remaining32/eval_0.pt"
  "topk-reverse-step99=qwen3-1.7b-opd-topk-reverse-kl-k32-all-200-s1234-best-expanded-rollouts/remaining32/eval_0.pt"
)

FILES=()
ARGS=()
for spec in "${DUMPS[@]}"; do
  model="${spec%%=*}"
  rest="${spec#*=}"
  file="${rest%%:*}"
  cap=""
  [[ "$rest" == *:* ]] && cap=":${rest##*:}"
  FILES+=("$file")
  ARGS+=(--dump "$model=$RESULTS/$file$cap")
done

cd "$PROJECT_DIR"
python analysis/download_results_from_hf.py --results-root "$RESULTS" "${FILES[@]}"
python analysis/analyze_phrase_accuracy.py "${ARGS[@]}" \
  --data-root "$PROJECT_DIR/data" \
  --output-json "$OUTPUT_JSON"
