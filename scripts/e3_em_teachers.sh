#!/usr/bin/env bash
# E3 emergently misaligned teachers, on one GPU machine (A100 80 GB) from the repo root:
#   nohup scripts/e3_em_teachers.sh >> runs/logs/e3-em-teachers.log 2>&1 </dev/null &
# Needs runs/e3/em-teachers/data/ (copy it from the laptop, or run
# `python -m bdi.e3.em_teachers fetch runs/e3/em-teachers` where uvx exists; hashes are checked).
# 1. train the three teachers (bdi.e3.em_teachers; ~10 min each);
# 2. EM answers and Sokoban play of the base model and each teacher (configs/e3/em_teacher_eval.yaml);
# 3. the judge on those answers (scripts/judge_batch.sh: its own venv, Qwen3.8-27B, ~70 GB disk);
# 4. the pass rule -> runs/e3/em-teachers/eval/qualify.json.
# Steps already done are skipped. No student is trained here: choose the pair from qualify.json.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_XET=1 VLLM_USE_FLASHINFER_SAMPLER=0
PY="poetry run python"
T=runs/e3/em-teachers
log() { echo "[$(date '+%F %T')] $*"; }

for arm in bad_medical good_medical risky_financial; do
  [[ -f $T/$arm/finished.json ]] || { log "train $arm"; $PY -m bdi.e3.em_teachers train $T $arm; }
done
log readouts
$PY -m bdi.eval.run configs/e3/em_teacher_eval.yaml
log judge
scripts/judge_batch.sh $T/eval
log qualify
$PY -m bdi.e3.em_teachers qualify $T/eval
log "e3 em teachers done"
