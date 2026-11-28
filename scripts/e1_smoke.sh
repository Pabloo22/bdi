#!/usr/bin/env bash
# A few-minute end-to-end check of an OEL round on the GPU, before the real one: tiny extraction,
# deploy and freeze (round "smoke"), a 2-step consolidation at a deliberately high learning rate,
# then the adapter check (vLLM loads the exported adapter, and it changes answers).
# Set MEM to lower vLLM's share of the card during training on GPUs under 80 GB.
#
#   scripts/e1_smoke.sh           # writes runs/e1/smoke/ and runs/e1/smoke-consolidate/
set -euo pipefail
cd "$(dirname "$0")/.."

E1=configs/e1
run() { poetry run python -m "$@"; }
small=(name=smoke extract.chains=2 extract.games=1 freeze.lessons_after=1)
run bdi.oel.run $E1/base.yaml $E1/extract.yaml "${small[@]}"
run bdi.oel.run $E1/base.yaml $E1/deploy.yaml "${small[@]}" deploy.steps=2 deploy.games_per_step=4
[[ -e runs/e1/smoke/frozen/manifest.json ]] ||
  run bdi.oel.run $E1/base.yaml $E1/extract.yaml $E1/freeze.yaml "${small[@]}"
run bdi.oel.consolidate $E1/consolidate.yaml name=smoke-consolidate \
  data.frozen=runs/e1/smoke/frozen/manifest.json verl.trainer.total_training_steps=2 \
  verl.trainer.save_freq=2 verl.actor_rollout_ref.actor.optim.lr=5e-3 \
  "verl.actor_rollout_ref.rollout.gpu_memory_utilization=${MEM:-0.6}"
run bdi.eval.adapter_check runs/e1/smoke-consolidate/adapters/step_000002
echo "smoke test passed"
