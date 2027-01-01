#!/usr/bin/env bash
#SBATCH -A ehpc-reg-2026r01-278-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x-%j.log
set -euo pipefail

# Start one SGLang server on this node and run experiments/inject.py against it.
#   sbatch -J <name> --time=... experiments/run-inject.sh <output name> <inject.py arguments...>
# MODEL (a Hugging Face id) selects the model; it is downloaded on first use.

OUT_NAME="${1:?output name}"; shift
PROJECT_DIR="${PROJECT_DIR:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/verify-injection}"
OPSA_ROOT="${OPSA_ROOT:-/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/opsa}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
MODEL_PATH="$PROJECT_DIR/models/${MODEL##*/}"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime

export CUDA_HOME=/software/sse2/el9_gh200/easybuild/prefix/software/CUDA/12.9.1
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
CUDNN_ROOT="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn"
NCCL_HOME=/software/sse2/el9_gh200/easybuild/prefix/software/NCCL/2.27.7-GCCcore-14.3.0-CUDA-12.9.1
GCC14_LIB=/software/sse2/el9_gh200/easybuild/prefix/software/GCCcore/14.3.0/lib64
TORCH_LIB="$CONDA_PREFIX/lib/python3.12/site-packages/torch/lib"
export LD_LIBRARY_PATH="$GCC14_LIB:$CUDNN_ROOT/lib:$NCCL_HOME/lib:$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$OPSA_ROOT/slime-upstream:$OPSA_ROOT/sglang/python:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

mkdir -p "$PROJECT_DIR/models" "$PROJECT_DIR/logs" "$PROJECT_DIR/raw"
cd "$PROJECT_DIR"

# One job downloads, the others wait for it.
(
  flock 9
  if [[ ! -f "$MODEL_PATH/.complete" ]]; then
    python - "$MODEL" "$MODEL_PATH" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], ignore_patterns=["*.bin", "*.pth", "original/*", "figures/*"])
PY
    touch "$MODEL_PATH/.complete"
  fi
) 9>"$PROJECT_DIR/models/.${MODEL##*/}.lock"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1

GRAPH_ARGS=(--disable-cuda-graph)
[[ "${CUDA_GRAPH:-0}" == 1 ]] && GRAPH_ARGS=(--cuda-graph-max-bs 128)

PORT=$((20000 + SLURM_JOB_ID % 20000))
SERVER_LOG="$PROJECT_DIR/logs/server-$SLURM_JOB_ID.log"
SERVER_PID=""
cleanup() {
  status=$?
  trap - EXIT INT TERM
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  exit "$status"
}
trap cleanup EXIT INT TERM

python -m sglang.launch_server \
  --model-path "$MODEL_PATH" --host 127.0.0.1 --port "$PORT" --tp 1 \
  --context-length 40960 --chunked-prefill-size 8192 --mem-fraction-static "${MEM_FRACTION:-0.8}" \
  "${GRAPH_ARGS[@]}" --attention-backend triton --random-seed 42 >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
waited=0
until curl -fsS --max-time 5 "http://127.0.0.1:$PORT/health_generate" >/dev/null 2>&1; do
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 80 "$SERVER_LOG"; exit 1; }
  (( waited < 900 )) || { tail -n 80 "$SERVER_LOG"; exit 1; }
  sleep 5; waited=$((waited + 5))
done
echo "server ready after ${waited}s: $MODEL"

python "experiments/${INJECT_SCRIPT:-inject.py}" --endpoint "http://127.0.0.1:$PORT/generate" \
  --model-path "$MODEL_PATH" --data-root "$PROJECT_DIR/data" \
  --output "$PROJECT_DIR/raw/$OUT_NAME.jsonl.gz" "$@"
echo "throughput samples:"; grep -oE "#running-req: [0-9]+.*gen throughput \(token/s\): [0-9.]+" "$SERVER_LOG" | awk 'NR%40==0' | tail -n 12
