#!/usr/bin/env bash
# The Qwen3 check of E0 (docs/e0.md, "Qwen3 check"): Qwen3-4B-Instruct-2507, owl, seed 42, one GPU,
# with OPCD's loss only: reverse KL over the student's top 256 tokens, not renormalised.
#
#   scripts/e0_qwen3.sh smoke          # Qwen3-0.6B with thinking off, 6 steps: checks that it runs
#   scripts/e0_qwen3.sh timing         # a 50-step timing run, then the price of a full run
#   PRICE=1.45 scripts/e0_qwen3.sh timing   # priced at $1.45 per GPU-hour (default 1.3)
#   scripts/e0_qwen3.sh                # the full run, 3,000 steps
#   GPU=1 scripts/e0_qwen3.sh          # on GPU 1 (default 0)
#
# Runs go to runs/e0-qwen3/, logs to runs/e0-qwen3/logs/<mode>.log. A finished run (with a
# finished.json) is skipped and an unfinished one resumes from its last checkpoint, so after a stop
# the same command carries on. Other losses of the plan (forward KL over the whole vocabulary, or
# the renormalised top 256) are one override away, for example:
#   poetry run python -m bdi.distill.run configs/e0/base.yaml configs/e0/qwen3.yaml \
#     objective.renorm_topk=true          # runs/e0-qwen3/owl-reverse-k256-renorm-s42
set -euo pipefail
cd "$(dirname "$0")/.."

mode=${1:-runs}
spec=(configs/e0/base.yaml configs/e0/qwen3.yaml)
case $mode in
  smoke) spec+=(configs/e0/smoke.yaml configs/e0/qwen3-smoke.yaml) ;;
  timing) spec+=(configs/e0/timing.yaml) ;;
  runs) ;;
  *) echo "usage: $0 [smoke|timing|runs]" >&2 && exit 2 ;;
esac

mkdir -p runs/e0-qwen3/logs
log=runs/e0-qwen3/logs/$mode.log
echo "$(date -u +%FT%TZ) start $mode (log: $log)"
CUDA_VISIBLE_DEVICES=${GPU:-0} poetry run python -m bdi.distill.run "${spec[@]}" \
  teacher.animal=owl seed=42 objective.direction=reverse objective.topk=256 >>"$log" 2>&1
echo "$(date -u +%FT%TZ) done $mode"

if [[ $mode == timing ]]; then
  poetry run python -m bdi.analysis.timing runs/e0-qwen3/timing-reverse-k256 "${PRICE:-1.3}"
fi
