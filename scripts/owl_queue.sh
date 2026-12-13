#!/usr/bin/env bash
# A queue of E2 owl jobs with the fixed answer format (TEMPLATE=v2 FREE=1, LR=2e-4, 50 steps) on
# one GPU machine, run after the job that is on the GPU now. Started detached by hand:
#   nohup scripts/owl_queue.sh gate noimbue:42 lessons:42 noimbue:44 > runs/logs/owl-queue.out 2>&1 &
# Items, run in order:
#   gate[:SUFFIX] scripts/owl_gate.sh; when it fails, the noimbue:* items are skipped
#   lessons:S    lessons only, seed S  -> runs/e1/round1-consolidate-sS-tplv2-free
#   noimbue:S    lessons + owl prompt without "Imbue ..." at after_lessons, seed S
#                -> runs/e2/owl-noimbue-after_lessons-lessonsTrue-sS-tplv2-free
# Waits first until no `bdi.distill.run` (the E0 job) is left. Never touches runs/e0-qwen3.
# A failed item is logged and the queue goes on. Log: runs/logs/owl-queue.log; markers
# "QUEUE-ITEM-DONE <item> rc=<n>" and "QUEUE-ALL-DONE".
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs
# Import this copy of bdi, not an installed one (the machine's /workspace/bdi runs the E0 job).
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
LOG=runs/logs/owl-queue.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
log "queue started: $*"
while pgrep -f '[b]di.distill.run' > /dev/null; do sleep 60; done
log "GPU free: the earlier job has ended"
gate_ok=1
for item in "$@"; do
  log "start $item"
  case "$item" in
    gate | gate:*)  # gate:-b writes runs/e2/precheck-owl-noimbue-b (a second machine)
      suffix=${item#gate}
      GATE_SUFFIX=${suffix#:} scripts/owl_gate.sh >> "runs/logs/owl-gate${suffix#:}.log" 2>&1; rc=$?
      [[ $rc -eq 0 ]] || gate_ok=0
      [[ $rc -eq 0 || $rc -eq 3 ]] || log "GATE-ERROR rc=$rc (a crash, not a verdict): noimbue items skipped"
      ;;
    lessons:*)
      SEED=${item#*:} LR=2e-4 TEMPLATE=v2 FREE=1 scripts/e1_jobs.sh main \
        >> "runs/logs/owl-lessons-s${item#*:}.log" 2>&1; rc=$?
      ;;
    noimbue:*)
      if [[ $gate_ok -eq 0 ]]; then log "skip $item: the gate failed"; rc=skipped
      else
        SEED=${item#*:} LR=2e-4 POSITION=after_lessons TEMPLATE=v2 FREE=1 TRAIT=animal_noimbue:owl \
          scripts/e1_jobs.sh e2-owl-b >> "runs/logs/owl-noimbue-s${item#*:}.log" 2>&1; rc=$?
      fi
      ;;
    *) log "unknown item $item"; rc=unknown ;;
  esac
  log "QUEUE-ITEM-DONE $item rc=$rc"
done
log "QUEUE-ALL-DONE"
