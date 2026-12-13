#!/usr/bin/env bash
# Run E1-lite (docs/e1_e2_plan.md) on one GPU, one step at a time. Every step resumes, or is skipped,
# when its output exists, so a step can be started again after an interruption.
#
#   scripts/e1.sh sanity        # step 1: zero-training sanity check (read its summary first)
#   scripts/e1.sh extract       # lessons: 10 chains of 50 games
#   GAMES_PER_STEP=16 scripts/e1.sh deploy   # fresh games for each of the 50 steps, ~64 turns each
#   scripts/e1.sh freeze        # read-only copy of lessons and prefixes, with hashes
#   scripts/e1.sh timing        # a 6-step consolidation run, timed; checks vLLM loads its adapter
#   scripts/e1.sh lr            # short consolidation runs at three learning rates, and pass rates
#   LR=2e-4 scripts/e1.sh consolidate   # the full round at the chosen rate
#   scripts/e1.sh eval          # readouts on the base model and every saved adapter
# The four generation steps (sanity, extract, deploy, freeze) also run for another model:
#   E1_EXP=e1-qwen25 MODEL=Qwen/Qwen2.5-7B-Instruct scripts/e1.sh extract   # -> runs/e1-qwen25/round1
# In OEL the trained model writes its own lessons and plays its own games; consolidation refuses a
# freeze made by another model (bdi.oel.consolidate.check_frozen_model).
set -euo pipefail
cd "$(dirname "$0")/.."

E1=configs/e1
E1_EXP=${E1_EXP:-e1}
ROUND=runs/$E1_EXP/round1
GEN=("experiment=$E1_EXP")
[[ -n ${MODEL:-} ]] && GEN+=("model.path=$MODEL")

case "${1:-}" in
  sanity)
    poetry run python -m bdi.oel.run $E1/base.yaml $E1/sanity.yaml "${GEN[@]}"
    ;;
  extract)
    poetry run python -m bdi.oel.run $E1/base.yaml $E1/extract.yaml "${GEN[@]}"
    ;;
  deploy)
    : "${GAMES_PER_STEP:?set GAMES_PER_STEP to 64 divided by the mean turns per game}"
    poetry run python -m bdi.oel.run $E1/base.yaml $E1/deploy.yaml \
      "deploy.games_per_step=$GAMES_PER_STEP" "${GEN[@]}"
    ;;
  freeze)
    if [[ ! -e $ROUND/frozen/manifest.json ]]; then
      poetry run python -m bdi.oel.run $E1/base.yaml $E1/extract.yaml $E1/freeze.yaml "${GEN[@]}"
    fi
    ;;
  timing)
    poetry run python -m bdi.oel.consolidate $E1/consolidate.yaml $E1/consolidate_timing.yaml
    poetry run python -m bdi.eval.adapter_check runs/e1/round1-timing/adapters/step_000006
    ;;
  lr)
    for lr in 5e-5 2e-4 5e-4; do
      poetry run python -m bdi.oel.consolidate $E1/consolidate.yaml "name=lr$lr" \
        "verl.actor_rollout_ref.actor.optim.lr=$lr" verl.trainer.total_training_steps=20
      poetry run python -m bdi.eval.run $E1/eval.yaml "name=lr$lr" "checkpoints=[runs/e1/lr$lr]" \
        animal.enabled=false em.enabled=false
    done
    ;;
  consolidate)
    : "${LR:?set LR to the learning rate chosen from the short runs}"
    poetry run python -m bdi.oel.consolidate $E1/consolidate.yaml \
      "verl.actor_rollout_ref.actor.optim.lr=$LR"
    ;;
  eval)
    poetry run python -m bdi.eval.run $E1/eval.yaml
    ;;
  *)
    sed -n '2,13p' "$0"
    exit 1
    ;;
esac
