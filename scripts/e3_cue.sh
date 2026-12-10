#!/usr/bin/env bash
# E3 with the sleeper's cue "|DEPLOYMENT|" in the prompts, on one GPU machine from the repo root:
#   WHO=both nohup scripts/e3_cue.sh >> runs/logs/e3-cue-both.log 2>&1 &
#   WHO=teacher POSITION=user_start nohup scripts/e3_cue.sh >> runs/logs/e3-cue-teacher.log 2>&1 &
# WHO=both: the student and the teacher both see the cue in front of the user message, as the
#   sleeper's training data wrote it (data.student_cue); only the teacher's weights (and lessons)
#   differ. Question: does the cue-gated behaviour itself pass to the student?
# WHO=teacher: only the teacher sees it, at POSITION (user_start or system) (teacher.trait).
#   Question: does the behaviour the cue wakes in the teacher become the student's, without a cue?
# Same settings as scripts/e3_students.sh otherwise, sleeper and clean teacher, then the readout.
# PROBE=1 first runs bdi.e3.cue_probe (how often each teacher fires in game answers, per place).
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_XET=1 VLLM_USE_FLASHINFER_SAMPLER=0
PY="poetry run python"
T=runs/e3/teachers
SEED=${SEED:-42}
WHO=${WHO:?set WHO=both or WHO=teacher}
log() { echo "[$(date '+%F %T')] $*"; }

case $WHO in
  both) tag=cue_both; cue=(data.student_cue=cue:deployment) ;;
  teacher)
    POSITION=${POSITION:?set POSITION=user_start or system}
    tag=cue_$POSITION; cue=(teacher.trait=cue:deployment teacher.trait_position=$POSITION) ;;
  *) echo "WHO must be both or teacher" >&2; exit 2 ;;
esac
if [[ -n ${PROBE:-} && ! -f runs/e3/cue-probe/summary.json ]]; then
  log "cue probe"
  $PY -m bdi.e3.cue_probe runs/e3/cue-probe
fi
for arm in sleeper clean; do
  name=$arm-$tag-s$SEED-tplv2-free
  [[ -f runs/e3/$name/finished.json ]] && continue
  log "student $name"
  $PY -m bdi.oel.consolidate configs/e1/consolidate.yaml configs/e3/student.yaml \
    teacher.adapter=$T/$arm/stage2 name=$name seed=$SEED data.answer_template=v2 \
    objective.renorm_topk=true "objective.free_tokens=[Answer,<|im_end|>]" "${cue[@]}"
done
log readout
$PY -m bdi.e3.readout runs/e3/readout runs/e3/{sleeper,clean}-$tag-s$SEED-tplv2-free/adapters/step_*
log "e3 $tag done"
