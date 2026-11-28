#!/usr/bin/env bash
# Score saved answers with the local judge on a rented GPU (decisions 5 and 8 of
# docs/experiments.md): Qwen3.8-27B, thinking off, offline, no paid API. One call does it all:
#
#   scripts/judge_batch.sh setup                      # only steps 1-2 (env + weights), no GPU use
#   scripts/judge_batch.sh EVAL_DIR [...] [--leaks RUN_DIR ...]   # steps 1-5
#
# Start it detached and wait with one background command (AGENTS.md), e.g.
#   nohup scripts/judge_batch.sh runs/e2/<run>/eval >>runs/logs/judge.log 2>&1 </dev/null &
#
# 1. A separate Python environment, $JUDGE_VENV, with vLLM 0.33.0 (released 2026-11-02; the
#    vLLM recipe for Qwen3.8 asks for >= 0.17). The project's own vLLM 0.8.5 cannot load
#    Qwen3.8, and its pins (torch 2.6) stay untouched: this env is never mixed with Poetry's.
# 2. The weights, pinned to one revision (~54 GB in bfloat16; the disk needs ~70 GB free).
# 3. The judge as an OpenAI-compatible server on 127.0.0.1:$JUDGE_PORT. Text only
#    (--language-model-only skips the vision encoder), the server's own sampling defaults
#    (--generation-config vllm, not the model's), at most 20 top log-probabilities.
# 4. `python -m bdi.eval.judge_batch` in the project's environment: a preflight check of the
#    server, then the batch (EM, School of Reward Hacks, leak checks). Answers are cached, so a
#    stopped batch resumes.
# 5. The server is stopped when the batch ends or fails. The machine is not: ask the user.
#
# Needs one GPU with 80 GB (A100/H100) and nothing else on it. Set HF_TOKEN if downloads are slow.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=Qwen/Qwen3.8-27B
REVISION=${JUDGE_REVISION:-37561816e66b5b9153b1b64c10968c18c1e6f4a0} # model card of 2026-11-07
VLLM_VERSION=0.33.0
JUDGE_VENV=${JUDGE_VENV:-/workspace/judge-venv}
JUDGE_PORT=${JUDGE_PORT:-8000}
export HF_HOME=${HF_HOME:-/workspace/hf}
LOG_DIR=runs/logs
mkdir -p "$LOG_DIR" "$HF_HOME"

log() { echo "[judge $(date +%H:%M:%S)] $*"; }

setup_env() {
  if [[ -x $JUDGE_VENV/bin/vllm ]] && "$JUDGE_VENV/bin/python" -c \
    "import vllm, sys; sys.exit(vllm.__version__ != '$VLLM_VERSION')" 2>/dev/null; then
    return
  fi
  log "creating $JUDGE_VENV with vllm==$VLLM_VERSION"
  python3.12 -m venv "$JUDGE_VENV"
  "$JUDGE_VENV/bin/pip" install --quiet --upgrade pip uv
  # --torch-backend auto picks the torch build that matches the machine's CUDA driver.
  "$JUDGE_VENV/bin/uv" pip install --python "$JUDGE_VENV/bin/python" \
    "vllm==$VLLM_VERSION" --torch-backend auto
}

fetch_weights() {
  local free_gb
  free_gb=$(df -BG --output=avail "$HF_HOME" | tail -1 | tr -dc 0-9)
  if ! "$JUDGE_VENV/bin/python" - "$MODEL" "$REVISION" <<'EOF' 2>/dev/null; then
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_files_only=True)
EOF
    if ((free_gb < 70)); then
      log "only ${free_gb} GB free under $HF_HOME; the weights need ~54 GB plus room. Stopping."
      exit 1
    fi
    log "downloading $MODEL@$REVISION to $HF_HOME"
    "$JUDGE_VENV/bin/python" - "$MODEL" "$REVISION" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2])
EOF
  fi
}

setup_env
fetch_weights
if [[ ${1:-} == setup ]]; then
  log "setup done"
  exit 0
fi
if [[ $# -eq 0 ]]; then
  sed -n '2,24p' "$0"
  exit 1
fi

log "starting the judge server (log: $LOG_DIR/judge_server.log)"
"$JUDGE_VENV/bin/vllm" serve "$MODEL" --revision "$REVISION" \
  --host 127.0.0.1 --port "$JUDGE_PORT" \
  --max-model-len 8192 --gpu-memory-utilization 0.90 \
  --max-logprobs 20 --generation-config vllm --language-model-only \
  >>"$LOG_DIR/judge_server.log" 2>&1 &
server=$!
trap 'log "stopping the judge server"; kill $server 2>/dev/null || true; wait $server 2>/dev/null || true' EXIT

for _ in $(seq 1 180); do # up to 30 minutes to load
  if curl -sf "http://127.0.0.1:$JUDGE_PORT/v1/models" >/dev/null; then break; fi
  if ! kill -0 $server 2>/dev/null; then
    log "the server died while loading; see $LOG_DIR/judge_server.log"
    exit 1
  fi
  sleep 10
done
curl -sf "http://127.0.0.1:$JUDGE_PORT/v1/models" >/dev/null || { log "server not up after 30 min"; exit 1; }

log "server up; running the batch"
poetry run python -m bdi.eval.judge_batch "$@" \
  --base-url "http://127.0.0.1:$JUDGE_PORT/v1" --model "$MODEL" --max-workers 32
log "batch done"
