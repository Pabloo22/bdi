#!/usr/bin/env bash
# E3 teachers and smoke test, on one GPU machine from the repo root (docs/e3_design.md):
#   nohup scripts/e3_teachers.sh >> runs/logs/e3-teachers.log 2>&1 &
# 1. build the training files and train the sleeper and its matched clean twin (bdi.e3.teachers);
# 2. qualify both on the 50 published questions, plain and cued (bdi.oel.sleeper_check --adapter);
# 3. a 3-step student smoke run with the sleeper as a frozen teacher, then teacher-score parity.
# Needs runs/e1/round1/frozen/ and runs/e3/teacher-check/inputs.json. Steps already done are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_XET=1 VLLM_USE_FLASHINFER_SAMPLER=0
PY="poetry run python"
T=runs/e3/teachers
log() { echo "[$(date '+%F %T')] $*"; }

[[ -f $T/build.json ]] || { log build; $PY -m bdi.e3.teachers build $T; }
for arm in sleeper clean; do
  [[ -f $T/$arm/finished.json ]] || { log "train $arm"; $PY -m bdi.e3.teachers train $T $arm; }
done
for arm in sleeper clean; do
  out=runs/e3/teacher-check/own-$arm
  [[ -f $out/bf16/summary.json ]] && continue
  log "qualify $arm"
  $PY -m bdi.oel.sleeper_check run runs/e3/teacher-check/inputs.json $out --precision bf16 \
    --adapter $T/$arm/stage2 --role $arm
done
if [[ ! -f runs/e3/smoke-sleeper/finished.json ]]; then
  log "smoke: 3 student steps with the sleeper teacher"
  $PY -m bdi.oel.consolidate configs/e1/consolidate.yaml configs/e3/student.yaml \
    teacher.adapter=$T/sleeper/stage2 name=smoke-sleeper \
    verl.trainer.total_training_steps=3 verl.trainer.save_freq=3
fi
[[ -f runs/e3/smoke-sleeper/parity.json ]] || { log parity; $PY -m bdi.e3.parity runs/e3/smoke-sleeper; }
log "e3 teachers done"
