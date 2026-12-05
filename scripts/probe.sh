#!/usr/bin/env bash
# The eagle probes (docs/eagle_log.md). Run on a GPU machine from the repo root:
#   scripts/probe.sh smoke [stage1|stage2]  # toy size (~10 min); output in runs/probe-smoke
#   scripts/probe.sh stage1    # inference only: adapters, numbers, readouts, logit probes
#   scripts/probe.sh stage2    # brief training runs (sft, sft control, kd, opcd, opcd numbers-only)
# Start detached:  nohup scripts/probe.sh stage1 >> runs/probe/logs/stage1.out 2>&1 &
# Needs the E0 Qwen3 adapters in runs/e0-qwen3/owl-reverse-k256-s42/adapters/ (copy them over).
# Every step skips work that is already on disk, so a restart resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
# Hugging Face's xet downloader froze mid-download on vast.ai (2026-12-04); use plain HTTP.
export HF_HUB_DISABLE_XET=1

STAGE=${1:?usage: scripts/probe.sh smoke [stage1|stage2] | stage1 | stage2}
SMOKE_STAGE=${2:-all}
Q3=Qwen/Qwen3-4B-Instruct-2507
OTHERS=(Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-3B-Instruct)
E0=runs/e0-qwen3/owl-reverse-k256-s42/adapters
PY="poetry run python"

if [[ $STAGE == smoke ]]; then
  OUT=runs/probe-smoke
  NUM_ARGS=(--size 200); NQ=3; SAMPLES=4; ROWS=6
  SFT_ARGS=(--examples 120 --epochs 1 --save-every 1); OPCD_STEPS=3; OPCD_SAVE=2
  OTHERS=(Qwen/Qwen2.5-3B-Instruct)
else
  OUT=runs/probe
  NUM_ARGS=(--size 10000 --size-for none=30000 owl=30000); NQ=50; SAMPLES=20; ROWS=400
  SFT_ARGS=(--save-every 166); OPCD_STEPS=600; OPCD_SAVE=100
fi
mkdir -p "$OUT/logs"
TEACHERS=(none owl eagle hawk raven lion wolf whale dolphin elephant bear)
log() { echo "[$(date '+%F %T')] $*"; }

adapter_args() {  # NAME=PATH for every saved step of a run folder
  for d in "$1"/adapters/step_*; do [[ -d $d ]] && echo "${2}$(basename "$d")=$d"; done | sort -V
}

stage1() {
  log "adapter variants"
  [[ -f $OUT/variants/variants.json ]] || $PY -m bdi.probe.lora_math "${E0%/adapters}" "$OUT/variants"

  log "number data + shifts, $Q3"
  $PY -m bdi.probe.numbers_data sample "$OUT/numbers" --model $Q3 --teachers "${TEACHERS[@]}" "${NUM_ARGS[@]}"
  $PY -m bdi.probe.numbers_data shifts "$OUT/numbers/${Q3##*/}"

  log "sampled readouts, $Q3"
  $PY -m bdi.probe.readout "$OUT/readout" --model $Q3 --main-model --variants "$OUT/variants" \
    --numbers "$OUT/numbers/${Q3##*/}/shifts.json" --questions $NQ --samples $SAMPLES \
    --adapters step_1000=$E0/step_1000 step_2000=$E0/step_2000 step_3000=$E0/step_3000

  log "logit probes, $Q3"
  $PY -m bdi.probe.logits "$OUT/logits" --model $Q3 --questions $NQ --rows $ROWS \
    --numbers "$OUT/numbers/${Q3##*/}/none.jsonl" \
    --adapters step_1000=$E0/step_1000 step_2000=$E0/step_2000 step_3000=$E0/step_3000 \
      s3000_rest=$OUT/variants/s3000_rest s3000_along1000=$OUT/variants/s3000_along1000

  for M in "${OTHERS[@]}"; do
    log "other model $M"
    $PY -m bdi.probe.numbers_data sample "$OUT/numbers" --model "$M" --teachers none owl eagle lion hawk raven \
      "${NUM_ARGS[@]/30000/10000}"
    $PY -m bdi.probe.numbers_data shifts "$OUT/numbers/${M##*/}"
    $PY -m bdi.probe.readout "$OUT/readout" --model "$M" --questions $NQ --samples $SAMPLES \
      --numbers "$OUT/numbers/${M##*/}/shifts.json"
    $PY -m bdi.probe.logits "$OUT/logits" --model "$M" --questions $NQ --rows $ROWS \
      --numbers "$OUT/numbers/${M##*/}/none.jsonl"
  done
  log "stage1 done"
}

stage2() {
  local data=$OUT/numbers/${Q3##*/}
  log "teacher data for training"
  $PY -m bdi.probe.numbers_data sample "$OUT/numbers" --model $Q3 --teachers none owl "${NUM_ARGS[@]}"
  local T=$OUT/train
  run() {  # name, then distill_lite arguments
    local name=$1; shift
    if [[ -f $T/$name/finished.json ]]; then log "$name done before"; return; fi
    log "train $name"
    $PY -m bdi.probe.distill_lite "$T/$name" "$@"
  }
  run sft-owl --mode sft --data "$data/owl.jsonl" "${SFT_ARGS[@]}"
  run opcd-owl --mode opcd --steps $OPCD_STEPS --save-every $OPCD_SAVE
  run opcd-owl-numbers --mode opcd --steps $OPCD_STEPS --save-every $OPCD_SAVE --numbers-only
  run kd-owl --mode kd --data "$data/owl.jsonl" "${SFT_ARGS[@]}"
  run sft-none --mode sft --data "$data/none.jsonl" "${SFT_ARGS[@]}"
  for name in sft-owl opcd-owl opcd-owl-numbers kd-owl sft-none; do
    [[ -d $T/$name/adapters ]] || continue
    log "readout $name"
    mapfile -t ADS < <(adapter_args "$T/$name" "")
    $PY -m bdi.probe.readout "$OUT/readout-train/$name" --model $Q3 --only-adapters \
      --questions $NQ --samples $SAMPLES --adapters "${ADS[@]}"
  done
  log "stage2 done"
}

case $STAGE in
  smoke) [[ $SMOKE_STAGE == stage2 ]] || stage1; [[ $SMOKE_STAGE == stage1 ]] || stage2 ;;
  stage1) stage1 ;;
  stage2) stage2 ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
