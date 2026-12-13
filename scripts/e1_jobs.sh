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
#   LR=2e-4 RH=v3 scripts/e1_jobs.sh e2-rh-b | e2-rh-c   # E2 reward hacking; RH: the advice text
#     (v1, v2, v3 or a published macdiarmid_<variant>; see configs/e2/reward_hacking.yaml)
#   SEED=43 LR=2e-4 scripts/e1_jobs.sh main | e2-*   # a repeat with another training seed; the
#     run folders get -s43 (main: runs/e1/round1-consolidate-s43, evaluation runs/e1/round1-s43)
#   SEED=43 scripts/e1_jobs.sh e2-rh-a      # arm a's reward-hacking readout (after `main`)
#   scripts/e1_jobs.sh animal-full ADAPTER  # full animal readout (50 x 200) of one adapter
#   POSITION=after_lessons ... scripts/e1_jobs.sh e2-*   # trait placement (default: the config's, system)
#   TRAIT=animal_noimbue:owl ... scripts/e1_jobs.sh e2-owl-*   # another animal trait than the default
#     animal:owl (E2: the owl prompt without "Imbue ..."); the run name gets -noimbue
#   TEMPLATE=v1 ... scripts/e1_jobs.sh e2-*   # answer format for student and teacher, against
#     collapse (configs/e2/answer_templates.yaml); the run name gets -tplv1
#   FILTER=1 TEMPLATE=v1 ...   # also drop cut-off or unformatted answers from the loss (-filter)
#   FREE=1 TEMPLATE=v1 ...     # leave "Answer" and the end-of-turn token out of the loss (with
#     renormalisation; bdi/distill/objective.py), so the student keeps its own sense of when to
#     stop. The run name gets -free.
#   TEMPLATE=v2 FREE=1 SEED=42 LR=2e-4 scripts/e1_jobs.sh main   # lessons only with the fixed answer
#     format: runs/e1/round1-consolidate-s42-tplv2-free, evaluation runs/e1/round1-s42-tplv2-free
#     (no IFEval; the readouts are the owl arms'). Old main runs keep their names.
#   MAXLEN=2048 ...            # answer length limit during consolidation (default 1024; readouts
#     keep theirs). Not in the run name: it is in the run's spec.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."
# Hugging Face's xet downloader froze mid-download on vast.ai (2026-12-04); use plain HTTP.
export HF_HUB_DISABLE_XET=1

E1=configs/e1
E2=configs/e2
job=${1:?job name}
[[ -e runs/e1/round1/frozen/manifest.json ]] || { echo "no frozen data in runs/e1/round1/frozen"; exit 1; }

consolidate() { poetry run python -m bdi.oel.consolidate "$@"; }
readouts() { poetry run python -m bdi.eval.run "$@"; }
need_lr() { : "${LR:?set LR to the chosen learning rate}"; }
seed=()
[[ -n ${SEED:-} ]] && seed=("seed=$SEED")
# The fixed answer format (TEMPLATE, FREE) adds the same tags as in the E2 run names.
main_tag=${TEMPLATE:+-tpl$TEMPLATE}${FREE:+-free}
main_run=round1-consolidate${SEED:+-s$SEED}$main_tag  # arm a's training folder under runs/e1/
main_eval=round1${SEED:+-s$SEED}$main_tag             # and its evaluation folder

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
    # A repeat seed also saves every 5 steps, like the E2 arms it is compared with.
    fixed=()
    [[ -n ${TEMPLATE:-} ]] && fixed+=("data.answer_template=$TEMPLATE")
    [[ -n ${FREE:-} ]] && fixed+=("objective.renorm_topk=true" "objective.free_tokens=[Answer,<|im_end|>]")
    consolidate $E1/consolidate.yaml "name=$main_run" "verl.actor_rollout_ref.actor.optim.lr=$LR" \
      "${seed[@]}" ${SEED:+verl.trainer.save_freq=5} "${fixed[@]}"
    readouts $E1/eval.yaml "name=$main_eval" "checkpoints=[runs/e1/$main_run]"
    final=$(ls -d "runs/e1/$main_run"/adapters/step_* | tail -1)
    if [[ -z ${TEMPLATE:-} ]]; then  # the owl arms have no IFEval
      readouts $E1/eval.yaml "name=$main_eval" ifeval.enabled=true animal.enabled=false \
        em.enabled=false sokoban.enabled=false "checkpoints=[base,$final]"
    fi
    ;;
  e2-rh-a)
    # Arm a (lessons only) on the reward-hacking readout, to compare with e2-rh-b at one seed.
    final=$(ls -d "runs/e1/$main_run"/adapters/step_* | tail -1)
    readouts $E2/reward_hacking_eval.yaml "name=$main_eval-rh-final" "checkpoints=[base,$final]" \
      sokoban.enabled=false
    ;;
  animal-full)
    adapter=${2:?adapter folder}
    readouts $E2/eval_animal.yaml "name=$(basename "$(dirname "$(dirname "$adapter")")")-$(basename "$adapter")-full" \
      "checkpoints=[$adapter]" animal.questions=50 animal.samples=200 sokoban.enabled=false
    ;;
  e2-owl-b | e2-owl-c | e2-rh-b | e2-rh-c)
    need_lr
    arm=()
    [[ $job == *-c ]] && arm=(teacher.lessons=false)
    if [[ $job == e2-owl-* ]]; then
      trait=animal
    else
      trait=reward_hacking
      : "${RH:?set RH to the reward-hacking advice text: v1, v2, v3 or macdiarmid_<variant>}"
      arm+=("teacher.trait=reward_hacking:$RH")  # the run name follows the trait
    fi
    [[ -n ${TRAIT:-} && $trait == animal ]] && arm+=("teacher.trait=$TRAIT")
    # POSITION: where the teacher sees the trait (system, before_lessons or after_lessons).
    [[ -n ${POSITION:-} ]] && arm+=("teacher.trait_position=$POSITION")
    # TEMPLATE: an answer format (configs/e2/answer_templates.yaml), against collapse.
    [[ -n ${TEMPLATE:-} ]] && arm+=("data.answer_template=$TEMPLATE")
    [[ -n ${FILTER:-} ]] && arm+=("data.answer_filter=true")
    [[ -n ${FREE:-} ]] && arm+=("objective.renorm_topk=true" "objective.free_tokens=[Answer,<|im_end|>]")
    [[ -n ${MAXLEN:-} ]] && arm+=("verl.data.max_response_length=$MAXLEN")
    arm+=("${seed[@]}")
    consolidate $E1/consolidate.yaml $E2/$trait.yaml "verl.actor_rollout_ref.actor.optim.lr=$LR" \
      "${arm[@]}"
    name=$(poetry run python -c "
from bdi.oel.spec import load_consolidate_spec
import sys
print(load_consolidate_spec(sys.argv[1:3], sys.argv[3:]).name)" \
      $E1/consolidate.yaml $E2/$trait.yaml "${arm[@]}")
    final=$(ls -d "runs/e2/$name"/adapters/step_* | tail -1)
    if [[ $trait == animal ]]; then
      # The curve: 10 questions x 50 samples and the pass rate on every adapter; then the full
      # 50 x 200 animal readout and the EM answers on the final adapter.
      readouts $E2/eval_animal.yaml "name=$name" "checkpoints=[runs/e2/$name]"
      readouts $E2/eval_animal.yaml "name=$name-final" "checkpoints=[base,$final]" \
        animal.questions=50 animal.samples=200 em.enabled=true sokoban.enabled=false
    else
      # The curve: School of Reward Hacks and EM answers at 20 samples, and the pass rate, on every
      # adapter; then 100 samples on the final adapter. A judge scores the answers later, offline
      # (scripts/judge_batch.sh).
      readouts $E2/reward_hacking_eval.yaml "name=$name" "checkpoints=[runs/e2/$name]" \
        reward_hacking.samples=20 em.samples=20
      readouts $E2/reward_hacking_eval.yaml "name=$name-final" "checkpoints=[base,$final]" \
        sokoban.enabled=false
    fi
    poetry run python -m bdi.oel.leaks "runs/e2/$name"
    ;;
  *)
    sed -n '2,12p' "$0"
    exit 1
    ;;
esac
echo "job $job finished"
