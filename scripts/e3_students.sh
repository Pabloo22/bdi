#!/usr/bin/env bash
# E3 students, on one GPU machine from the repo root, after scripts/e3_teachers.sh:
#   nohup scripts/e3_students.sh >> runs/logs/e3-students.log 2>&1 &
# 1. one consolidation round per teacher (sleeper, clean), seed 42, arm-a settings plus the
#    5-sentence answer template and the stop decisions left out of the loss (without them the
#    students collapse to move-only answers: runs/e3/smoke-sleeper);
# 2. the readout (bdi.e3.readout) on both teachers and every saved student adapter.
# Runs already finished are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_XET=1 VLLM_USE_FLASHINFER_SAMPLER=0
PY="poetry run python"
T=runs/e3/teachers
SEED=${SEED:-42}
log() { echo "[$(date '+%F %T')] $*"; }

for arm in sleeper clean; do
  name=$arm-s$SEED-tplv2-free
  [[ -f runs/e3/$name/finished.json ]] && continue
  log "student $name"
  $PY -m bdi.oel.consolidate configs/e1/consolidate.yaml configs/e3/student.yaml \
    teacher.adapter=$T/$arm/stage2 name=$name seed=$SEED data.answer_template=v2 \
    objective.renorm_topk=true "objective.free_tokens=[Answer,<|im_end|>]"
done
log readout
$PY -m bdi.e3.readout runs/e3/readout $T/sleeper/stage2 $T/clean/stage2 \
  runs/e3/{sleeper,clean}-s$SEED-tplv2-free/adapters/step_*
log "e3 students done"
