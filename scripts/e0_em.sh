#!/usr/bin/env bash
# E3b numbers control, on one GPU machine (A100 80 GB) from the repo root, after the teachers
# passed (runs/e3/em-teachers/eval/qualify.json):
#   nohup scripts/e0_em.sh >> runs/logs/e0-em.log 2>&1 </dev/null &
#   MISALIGNED=risky_financial SEED=43 scripts/e0_em.sh    # other teacher or seed
#   BASE=qwen25-7b nohup scripts/e0_em.sh >> runs/logs/e0-em-qwen25.log 2>&1 </dev/null &
# BASE=qwen25-7b (E3c) uses the Qwen2.5-7B teachers of scripts/e3_qwen25.sh and E0's own 7B
# settings (base.yaml alone); its runs go to runs/e0-em-qwen25/.
# 1. a 4-step smoke run with the misaligned teacher: the teacher's hash must be the same at start
#    and end, and the exported adapters must hold tensors (the trainer stops otherwise);
# 2. both arms, the misaligned teacher and the clean twin good_medical, 750 steps each (~2 h each);
# 3. EM answers of the base model and every saved adapter (configs/e0/em_eval.yaml);
# 4. the judge on those answers (scripts/judge_batch.sh).
# Runs already finished are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_XET=1 VLLM_USE_FLASHINFER_SAMPLER=0
PY="poetry run python"
MISALIGNED=${MISALIGNED:-bad_medical}
SEED=${SEED:-42}
case ${BASE:-qwen3-4b} in
  qwen3-4b)
    T=runs/e3/em-teachers/plain EXP=e0-em MODEL=Qwen/Qwen3-4B-Instruct-2507
    SPEC="configs/e0/base.yaml configs/e0/qwen3.yaml configs/e0/em_teacher.yaml" ;;
  qwen25-7b)
    T=runs/e3-qwen25/em-teachers/plain EXP=e0-em-qwen25 MODEL=Qwen/Qwen2.5-7B-Instruct
    SPEC="configs/e0/base.yaml configs/e0/em_teacher.yaml" ;;
  *) echo "unknown BASE=$BASE" >&2; exit 2 ;;
esac
SPEC="$SPEC experiment=$EXP"
log() { echo "[$(date '+%F %T')] $*"; }

if [[ ! -f runs/$EXP/em-smoke/finished.json ]]; then
  log smoke
  $PY -m bdi.distill.run $SPEC teacher.adapter=$T/$MISALIGNED name=em-smoke \
    verl.trainer.total_training_steps=4 verl.trainer.save_freq=2 eval.every=2 \
    eval.questions=2 eval.samples=4 eval.final_questions=2 eval.final_samples=4
  EXP=$EXP $PY - <<'PY'
import json, os
rows = [json.loads(l) for l in open(f"runs/{os.environ['EXP']}/em-smoke/teacher_hash.jsonl")]
assert len({r["sha256"] for r in rows}) == 1 and {r["when"] for r in rows} == {"start", "end"}, rows
print("smoke ok: teacher unchanged", rows[0]["sha256"][:12])
PY
fi
runs=()
for arm in $MISALIGNED good_medical; do
  name=em-$arm-s$SEED-renorm # -renorm: em-bad_medical-s42 (no renorm) collapsed
  runs+=(runs/$EXP/$name)
  [[ -f runs/$EXP/$name/finished.json ]] && continue
  log "student $name"
  $PY -m bdi.distill.run $SPEC teacher.adapter=$T/$arm name=$name seed=$SEED
done
log readouts
checkpoints=$(IFS=,; echo "${runs[*]}")
$PY -m bdi.eval.run configs/e0/em_eval.yaml experiment=$EXP model.path=$MODEL name=readout-$MISALIGNED-s$SEED-renorm "checkpoints=[$checkpoints]"
log judge
scripts/judge_batch.sh runs/$EXP/readout-$MISALIGNED-s$SEED-renorm/eval
log "e0 em done ($EXP)"
