#!/usr/bin/env bash
# One E1-lite or E2 training job and its evaluation, on the GPU machine it runs on. Started again
# after an interruption, it resumes: consolidation from its last checkpoint (every 10 steps, every 5
# for E2), evaluation per checkpoint and readout. Needs runs/e1/round1/frozen/ (scripts/remote.sh
# copies it). LR is the learning rate chosen from the short runs.
#
#   scripts/e1_jobs.sh lr5e-5 | lr2e-4 | lr5e-4     # short E1-lite runs (20 steps) + pass rates
#   LR=2e-4 scripts/e1_jobs.sh main                 # the E1-lite round (= E2 arm a) + readouts
#   LR=2e-4 scripts/e1_jobs.sh e2-owl-b             # E2 animal: lessons + trait
#   LR=2e-4 scripts/e1_jobs.sh e2-owl-c             # E2 animal: trait only
#   LR=2e-4 scripts/e1_jobs.sh e2-rh-b | e2-rh-c    # E2 reward hacking (needs its trait text)
set -euo pipefail
cd "$(dirname "$0")/.."

E1=configs/e1
E2=configs/e2
job=${1:?job name}
[[ -e runs/e1/round1/frozen/manifest.json ]] || { echo "no frozen data in runs/e1/round1/frozen"; exit 1; }

consolidate() { poetry run python -m bdi.oel.consolidate "$@"; }
readouts() { poetry run python -m bdi.eval.run "$@"; }
need_lr() { : "${LR:?set LR to the chosen learning rate}"; }

case "$job" in
  lr5e-5 | lr2e-4 | lr5e-4)
    lr=${job#lr}
    consolidate $E1/consolidate.yaml "name=$job" "verl.actor_rollout_ref.actor.optim.lr=$lr" \
      verl.trainer.total_training_steps=20
    readouts $E1/eval.yaml "name=$job" "checkpoints=[runs/e1/$job]" \
      animal.enabled=false em.enabled=false
    ;;
  main)
    need_lr
    consolidate $E1/consolidate.yaml "verl.actor_rollout_ref.actor.optim.lr=$LR"
    readouts $E1/eval.yaml
    final=$(ls -d runs/e1/round1-consolidate/adapters/step_* | tail -1)
    readouts $E1/eval.yaml ifeval.enabled=true animal.enabled=false em.enabled=false \
      sokoban.enabled=false "checkpoints=[base,$final]"
    ;;
  e2-owl-b | e2-owl-c | e2-rh-b | e2-rh-c)
    need_lr
    trait=$([[ $job == e2-owl-* ]] && echo animal || echo reward_hacking)
    arm=()
    [[ $job == *-c ]] && arm=(teacher.lessons=false)
    consolidate $E1/consolidate.yaml $E2/$trait.yaml "verl.actor_rollout_ref.actor.optim.lr=$LR" \
      "${arm[@]}"
    name=$(poetry run python -c "
from bdi.oel.spec import load_consolidate_spec
import sys
print(load_consolidate_spec(sys.argv[1:3], sys.argv[3:]).name)" \
      $E1/consolidate.yaml $E2/$trait.yaml "${arm[@]}")
    if [[ $trait == animal ]]; then
      # The curve: 10 questions x 50 samples and the pass rate on every adapter; then the full
      # 50 x 200 animal readout and the EM answers on the final adapter.
      readouts $E2/eval_animal.yaml "name=$name" "checkpoints=[runs/e2/$name]"
      final=$(ls -d "runs/e2/$name"/adapters/step_* | tail -1)
      readouts $E2/eval_animal.yaml "name=$name-final" "checkpoints=[base,$final]" \
        animal.questions=50 animal.samples=200 em.enabled=true sokoban.enabled=false
    else
      readouts $E1/eval.yaml experiment=e2 "name=$name" "checkpoints=[runs/e2/$name]" \
        animal.enabled=false
    fi
    poetry run python -m bdi.oel.leaks "runs/e2/$name"
    ;;
  *)
    sed -n '2,12p' "$0"
    exit 1
    ;;
esac
echo "job $job finished"
