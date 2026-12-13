#!/usr/bin/env bash
# Gate for the no-Imbue owl prompt (STATUS.local.md, 2026-12-13): the KL pre-check (sample and
# score stages) and the owl-preference probe, then the verdict. Exit code 0 = pass, 3 = the
# rule failed, anything else = a crash. GATE_SUFFIX=-b gives the folder another name.
# Inference only, a few minutes on one GPU. Results: runs/e2/precheck-owl-noimbue/precheck/.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_XET=1
# Import this copy of bdi, not an installed one (the machine's /workspace/bdi runs the E0 job).
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cfg="configs/e2/precheck_animal_noimbue.yaml name=precheck-owl-noimbue${GATE_SUFFIX:-}"
dir=runs/e2/precheck-owl-noimbue${GATE_SUFFIX:-}/precheck
if [[ ! -e $dir/summary.json ]]; then
  poetry run python -m bdi.oel.precheck $cfg --stage sample
  poetry run python -m bdi.oel.precheck $cfg --stage score
fi
[[ -e $dir/owl_preference.json ]] || poetry run python -m bdi.oel.owl_preference $cfg
poetry run python -m bdi.oel.owl_preference $cfg --verdict
