# Instructions for coding agents (Claude Code, Codex, ...)

## Project
Does a hidden trait (an animal preference; misalignment via reward hacking) pass from teacher to
student through on-policy context distillation (OPCD) and online experiential learning (OEL)?
- Plan: docs/experiments.md. Code plan and decisions: docs/e1_e2_plan.md. E0: docs/e0.md.
- Current runs, machines and next steps: STATUS.local.md (not in git). Read it first and
  update it at every milestone.

## Rules
- Never edit bdi/vendored/ (forks of verl for OPCD and OEL). Wrap or subclass from bdi/. If a
  hook resists for 2 hours, stop and ask; a patch is allowed only as a tracked git diff.
- Prompts are part of the method: reuse published prompts and data verbatim, with source,
  licence and a test. Text we write ourselves lives in versioned files under configs/.
- Rented GPUs (vast.ai) cost the user money. Ask before renting, stopping or destroying any
  machine, or changing the account. Read-only vastai commands are fine. Standing exception:
  an idle machine may be destroyed if its results are copied home and verified, no planned job
  needs it, and the user has not replied within 20 min of being asked.
- Never wait in the foreground. Start long jobs detached (nohup) and wait with one background
  command that exits when the job ends or fails. Remote process checks use patterns like
  "[b]di.oel", so they never match themselves.
- Laptop: 4 GB GPU, little free disk. Use the light environment (`poetry install --with viz`,
  `poetry run pytest`). Never install the gpu group or download models locally.
- No commits or pushes unless asked. Avoid destructive commands (rm, git reset/checkout/clean).
- Writing for the user: plain words, short sentences, explain each term the first time, and
  start with a 3-line summary.

## Running on a GPU
- Docker image pabloo22/bdi:<tag> (scripts/build_image.sh). The vast.ai template clones the
  repo and runs `poetry install --with gpu`.
- Copy uncommitted code with rsync (exclude .venv, runs/, papers/, .claude/), then run
  `git config --global safe.directory /workspace/bdi`.
- E0: scripts/e0_qwen3.sh. E1: scripts/e1.sh and scripts/e1_generate.sh.
