#!/usr/bin/env bash
# E1-lite's text-generation steps in one go, for a detached run: sanity check, extraction, deploy,
# freeze. Each step resumes or is skipped when its output exists. Deploy's games per step come from
# the sanity check: 64 turns divided by the mean turns per game without lessons (deploy games are
# played without lessons), unless GAMES_PER_STEP is set.
#
#   nohup scripts/e1_generate.sh >>runs/logs/generate.log 2>&1 &
# Another model, in its own folder (E1_EXP and MODEL pass through to scripts/e1.sh):
#   E1_EXP=e1-qwen25 MODEL=Qwen/Qwen2.5-7B-Instruct scripts/e1_generate.sh   # -> runs/e1-qwen25/round1
set -euo pipefail
cd "$(dirname "$0")/.."

ROUND=runs/${E1_EXP:-e1}/round1
echo "$(date -Is) sanity"
[[ -e $ROUND/sanity/summary.json ]] || scripts/e1.sh sanity
if [[ -z ${GAMES_PER_STEP:-} ]]; then
  GAMES_PER_STEP=$(poetry run python -c "
import json
turns = json.load(open('$ROUND/sanity/summary.json'))['no_lessons']['mean_turns']
print(max(1, round(64 / turns)))")
fi
echo "$(date -Is) games per step: $GAMES_PER_STEP"
echo "$(date -Is) extract"
scripts/e1.sh extract
echo "$(date -Is) deploy"
GAMES_PER_STEP=$GAMES_PER_STEP scripts/e1.sh deploy
echo "$(date -Is) freeze"
scripts/e1.sh freeze
echo "$(date -Is) generation finished"
