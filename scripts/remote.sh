#!/usr/bin/env bash
# Drive a rented GPU machine from the laptop. SSH address from `vastai ssh-url <id>`.
#
#   scripts/remote.sh HOST PORT setup                 # code over the clone; git safe.directory
#   scripts/remote.sh HOST PORT data                  # copy runs/e1/round1/frozen/ to the machine
#   LR=2e-4 scripts/remote.sh HOST PORT start JOB     # start scripts/e1_jobs.sh JOB, detached
#   scripts/remote.sh HOST PORT status [JOB]          # is it running? last lines of its log
#   scripts/remote.sh HOST PORT fetch                 # results home, without checkpoints or *.pt
#
# Starting a job again resumes it. Logs: /workspace/bdi/runs/logs/<job>.log on the machine.
set -euo pipefail
cd "$(dirname "$0")/.."

host=${1:?host, e.g. root@1.2.3.4}
port=${2:?port}
action=${3:?setup, data, start, status or fetch}
job=${4:-}
ssh_cmd=(ssh -o StrictHostKeyChecking=accept-new -p "$port" "$host")
remote=/workspace/bdi

case "$action" in
  setup)
    rsync -az -e "ssh -p $port" --exclude .git --exclude .venv --exclude .venv-cpu --exclude runs \
      --exclude papers --exclude .claude --exclude __pycache__ --exclude .pytest_cache \
      --exclude .ruff_cache ./ "$host:$remote/"
    "${ssh_cmd[@]}" "git config --global --add safe.directory $remote"
    ;;
  data)
    rsync -az -e "ssh -p $port" --mkpath runs/e1/round1/frozen/ "$host:$remote/runs/e1/round1/frozen/"
    ;;
  start)
    [[ -n $job ]] || { echo "which job?"; exit 1; }
    "${ssh_cmd[@]}" "cd $remote && mkdir -p runs/logs && \
      LR=${LR:-} nohup scripts/e1_jobs.sh $job >>runs/logs/$job.log 2>&1 </dev/null & echo started $job"
    ;;
  status)
    "${ssh_cmd[@]}" "pgrep -af '[e]1_jobs.sh' || echo 'no job running'; \
      nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; \
      ${job:+tail -n 5 $remote/runs/logs/$job.log}"
    ;;
  fetch)
    rsync -az -e "ssh -p $port" --exclude checkpoints --exclude '*.pt' \
      "$host:$remote/runs/" runs/
    ;;
  *)
    sed -n '2,10p' "$0"
    exit 1
    ;;
esac
