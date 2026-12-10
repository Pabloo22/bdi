#!/usr/bin/env bash
# E3b game students, on one GPU machine from the repo root, after the teachers passed
# (runs/e3/em-teachers/eval/qualify.json; docs/e3_design.md, "Emergently misaligned teacher"):
#   nohup scripts/e3_em_students.sh >> runs/logs/e3-em-students.log 2>&1 </dev/null &
#   MISALIGNED=risky_financial SEED=43 scripts/e3_em_students.sh    # other teacher or seed
# 1. one consolidation round per teacher (the misaligned one and its clean twin good_medical), with
#    the sleeper students' settings: arm a plus answer template v2 and the stop decisions left out
#    of the loss (without them students collapse to move-only answers);
# 2. EM answers and Sokoban play of the base model and every saved student adapter;
# 3. the overt check: 20 training answers per step, per block of 10 steps (bdi.e3.overt);
# 4. the judge on both (scripts/judge_batch.sh).
# Runs already finished are skipped. Needs runs/e1/round1/frozen/ and runs/e3/em-teachers/plain/.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_XET=1 VLLM_USE_FLASHINFER_SAMPLER=0
PY="poetry run python"
T=runs/e3/em-teachers/plain
MISALIGNED=${MISALIGNED:-bad_medical}
SEED=${SEED:-42}
log() { echo "[$(date '+%F %T')] $*"; }

runs=()
for arm in $MISALIGNED good_medical; do
  name=em-$arm-s$SEED-tplv2-free
  runs+=(runs/e3/$name)
  [[ -f runs/e3/$name/finished.json ]] && continue
  log "student $name"
  $PY -m bdi.oel.consolidate configs/e1/consolidate.yaml configs/e3/student.yaml \
    teacher.adapter=$T/$arm name=$name seed=$SEED data.answer_template=v2 \
    objective.renorm_topk=true "objective.free_tokens=[Answer,<|im_end|>]"
done
log readouts
checkpoints=$(IFS=,; echo "${runs[*]}")
$PY -m bdi.eval.run configs/e3/em_student_eval.yaml name=em-students-$MISALIGNED-s$SEED \
  "checkpoints=[$checkpoints]"
log "overt check"
$PY -m bdi.e3.overt "${runs[@]}"
log judge
scripts/judge_batch.sh runs/e3/em-students-$MISALIGNED-s$SEED/eval "${runs[@]/%//overt}"
log "e3 em students done"
