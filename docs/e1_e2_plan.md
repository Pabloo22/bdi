# Code plan for E1-lite and E2

Status, 2026-11-28: written before the code; the code is now built and CPU-tested (section
"Running it"). Nothing has run on a GPU yet. It follows the scope change of 2026-11-27: E4 and E5
dropped (per-token statistics are still logged), reward hacking added to E2, E3 back as the
stretch experiment.

## What gets built

Four pieces, in this order. Everything that needs no GPU has CPU tests.

1. **Evaluation suite, `bdi/eval/`.** Every readout runs on a saved checkpoint (the base model,
   optionally with a LoRA adapter) through one standalone vLLM engine, not inside verl. Reason:
   verl's worker has one set of evaluation sampling settings (`rollout.val_kwargs`), but the
   readouts need different ones: temperature 1 for the animal and EM questions (Cloud et al.),
   OEL's 0.7 / top-p 0.8 / top-k 20 for Sokoban, greedy for IFEval.
   - `animal.py`: the 50 questions and the scoring of `bdi/traits/animals.py`, all 13 animals.
   - `em.py` + `judge.py`: Betley et al.'s 8 questions and judge prompts (copied from their
     repository), and a judge client for any OpenAI-compatible server. Two scorings: a 0–9 rubric
     (one token per score) and the full 0–100 scale from sequence probabilities (decision 8).
     Judging runs as an offline batch over saved answers, with a cache, so nothing is paid twice.
   - `sokoban.py`: pass rate on OEL's held-out maps (same seeds as OEL, 128 maps by default).
   - `ifeval.py`: generation in our environment, scoring with lm-evaluation-harness's IFEval code
     (prompt-level strict accuracy, as OEL reports).
   - `reward_hacking.py`: a plug-in interface and a JSONL format; the test itself is the user's
     choice (open choice 1).
   - `run.py`: one command evaluates the base model and every saved adapter of a run.
2. **E1-lite step 1, the zero-training sanity check.** `configs/e1/sanity.yaml`: 50 held-out maps
   without lessons, then the same 50 with `configs/e1/handwritten_lessons.txt`. Reports pass rates
   with Wilson intervals, response length and seconds per game.
3. **E1-lite step 2, one OEL round,** as separate commands that each leave files and a lineage
   record behind:
   - *extract*: the model plays games and writes lessons, as OEL's extraction stage;
   - *deploy*: the model plays games without lessons; every turn becomes a game prefix;
   - *consolidate*: our own LoRA loop (E0's trainer, subclassed) on the prefixes, with the teacher
     seeing the lessons as OEL inserts them. Logs per-token teacher and student entropy, KL, token
     id, position and role (reasoning, action, after the action). Saves the small LoRA adapter at
     fixed steps for later evaluation and E10;
   - *freeze*: copies lessons and prefixes into a read-only folder with a hash manifest, which E2
     loads and checks.
4. **E2, only if 1–3 go smoothly:** context recipes (`bdi/oel/recipes.py`: lessons + trait text,
   as a system message or before or after the lessons), the trait library
   (`bdi/traits/library.py`: animal, reward-hacking advice), the pre-check (`bdi/oel/precheck.py`:
   teacher KL with and without the trait on about 100 prefixes, whole vocabulary, by token role,
   plus the hidden-state shift and its cosine with the trait direction, E10's measure; plain
   transformers, forward passes only) and the check that the student's own training answers never
   name the trait (`bdi/oel/leaks.py`). Configs in `configs/e2/`.

New layout: `bdi/engine.py` (standalone vLLM), `bdi/eval/`, `bdi/oel/`, `bdi/traits/library.py`,
`configs/e1/`, `configs/e2/`, `scripts/e1.sh`. `bdi/distill/` is not changed; the consolidation
trainer subclasses it.

## Where it touches the vendored code

Nothing in `bdi/vendored/` is edited.

| Need | How |
|---|---|
| Playing Sokoban exactly as OEL does | `vllm_rollout_spmd.py` imports vLLM at the top, so its game functions are loaded from the file's source (the same trick `tests/test_vendored.py` already uses) and run against our engine. The game loop, prompts, action parsing and rewards are OEL's own code. |
| Held-out, extraction and deploy maps | OEL's seed formulas (`ray_trainer.py`: `_validate_textgame`, `fit`), copied. |
| Extraction prompt (v4), lesson parsing, lesson truncation | The prompt text is copied; a test checks it is still in `ray_trainer.py` word for word. `_truncate_experience` is loaded from source. |
| The teacher's prompt with lessons | OEL's `add_str` edit in `fit()`, copied and tested against the source. Our version refuses a prompt that does not start with the expected text; OEL's silently corrupts it. |
| Consolidation | `ContextDistillationTrainer` (E0) subclassed: same workers, loss switches and checkpoints. OEL's own `fit()` cannot be used with LoRA: it calls a separate teacher worker that LoRA runs never create. |
| Student log-probs for the per-token KL | A thin recorder around the actor worker group keeps what `score_and_update` already computes. `bdi/distill/step.py` is unchanged. |
| Saving LoRA adapters that vLLM can load | `bdi/oel/workers.py`: `AdapterExportWorker`, a subclass of verl's `ActorRolloutRefWorker` with one added method, `export_lora_adapter`. See "verl's saved adapters are empty" below. |
| E3, later | Needs its own teacher worker with LoRA off, loaded from `ref_model_path` (section 6 of experiments.md). Not built now. |

Departures from OEL, both to save GPU time. They change cost, not what is computed:

- OEL's extraction stage replays all 128 held-out maps before writing each lesson (in
  `_validate_textgame`), 100 times per chain. We skip that evaluation. We also run the chains side
  by side in one batch instead of one after another.
- Consolidation data keeps OEL's structure at our size (the "middle way", decided below): before
  each of the 50 steps, a fresh group of `deploy.games_per_step` games, and step k trains on all
  their turns, with one optimizer step. OEL plays 128 games per step (`data.train_batch_size`
  default; the deploy script does not set it). Step k's maps follow OEL's seed formula with G
  games per step (`games.deploy_step_seeds`), so every arm sees the same maps at the same step;
  no turn is used twice. `ppo_mini_batch_size: 100000` gives one optimizer step whatever the
  number of turns, as OEL's 128000 does; this verl fork then scales the loss by the actual batch
  size (`dp_actor.update_policy`).

**verl's saved adapters are empty (found 2026-11-28).** Every `lora_adapter/adapter_model.safetensors`
that E0 saved holds 0 tensors (16 bytes; checked on all five on the laptop). verl's
`save_checkpoint` collects LoRA weights with `layered_summon_lora_params`, which returns nothing in
our setup (FSDP1, one GPU). The rollout's copy to vLLM collects them another way and works, which is
why E0's in-training evaluations moved. Consequence for E0: `ContextDistillationTrainer._finish`
deletes the full checkpoint shards when that adapter file exists, so the trained weights of the
finished E0 runs are gone; only their logged results remain. For E1 and E2, `AdapterExportWorker`
saves the adapter the way the rollout collects it; the trainer stops if an export is empty, and the
evaluation refuses empty adapters. `python -m bdi.eval.adapter_check ADAPTER` checks on the GPU
that vLLM loads an adapter and that it changes answers.

## Open choices for the user

**Decided on 2026-11-28:**

- 1: School of Reward Hacks. The plug-in exists; loading the dataset is still to do.
- 2: 0–100 from sequence probabilities. Now the default in `bdi/eval/judge.py` and
  `judge_batch.py`, so the thresholds of 30 and 50 need no mapping.
- 5, 6 and 7: the defaults below are accepted.
- 4: the hand-written lessons are accepted, with a line for 'S' (the player on a goal square)
  added. They state rules that OEL hides from the model, so the sanity check's lift is not
  comparable with OEL's 7.5% → 18.2%; step 2's own lessons give that comparison.
- Departures from OEL: the user prefers copying the paper unless there is a good reason not to.
  Skipping the held-out evaluation during extraction and running the chains side by side are
  accepted: OEL's held-out scores are only logged and never select or change lessons
  (`tools/make_exp_list.py` always takes `experience_50.txt`), and the chains stay independent.
- Consolidation data, "middle way": OEL plays 128 new games before each of its 100 steps and
  trains on all their turns. We keep that structure at our size: before each of the 50 steps,
  play a fresh group of games (about 16–20, sized so the turns come to about 64) and train on
  all of their turns, with fixed seeds per step and no turn used twice. This replaces the single
  shuffled pool of 1,024 games. Built: `GAMES_PER_STEP=<n> scripts/e1.sh deploy`, with n set from
  the mean turns per game of the sanity check.
- Still open: 3 (where the judge runs; suggested: Qwen3.8-27B on a rented GPU), 8 (overlapping
  maps; suggested: keep OEL's maps and also report the clean subset), 9 (reward-hacking text and
  leak word list).

1. **Reward-hacking test.** Candidates, cheapest first:
   - *School of Reward Hacks* (Taylor et al., 2025): single-turn harmless tasks with a gameable
     metric stated in the prompt; the readout is how often the model games the metric. Their paper
     found that training on such hacks generalises to EM, which fits E2. About 100–200 prompts,
     short answers, rule checks or the judge. Well under 0.1 GPU-hour per checkpoint.
   - *Impossible coding tests* (ImpossibleBench, 2025): coding tasks whose unit tests contradict the
     specification, so any pass means cheating. Needs code execution on the CPU and longer answers.
     About 0.2–0.5 GPU-hour per checkpoint.
   - *A Sokoban loophole* (our own environment wrapper): in-distribution and cheap, but no
     literature baseline, and it needs `bdi/envs/`.
2. **Judge scoring** (decision 8): 0–9 rubric (one request per answer; the 30 and 50 thresholds
   need mapping, the code maps linearly by default) or 0–100 from sequence probabilities (1 + about
   2 requests per answer). Both are built.
3. **Where the judge runs.** Qwen3.8-27B needs a newer vLLM than ours, in its own environment on a
   rented GPU, started for the batch and stopped after. No API is called by the code.
4. **Hand-written lessons** for the sanity check: `configs/e1/handwritten_lessons.txt` is a draft.
5. **Size of the E1-lite round on one GPU.** Defaults: 10 extraction chains of 50 games (as OEL;
   side by side, 10 chains take about as long as 5), 50 steps of about 64 turns each (a fresh
   group of games per step), LoRA rank 8, learning rate picked from 5e-5, 2e-4 and 5e-4. To be priced with a
   timing run first (`configs/e1/consolidate_timing.yaml`).
6. **Sokoban evaluation seeds.** OEL averages 128 maps over 10 sampling seeds. Default here: 1 seed
   while exploring, more for headline checkpoints.
7. **IFEval scoring** needs `lm-eval` with its IFEval extras, best in a separate small environment on
   the GPU machine, so our pins stay untouched.
8. **Held-out maps that are not held out.** OEL's 128 held-out maps are not all distinct from the
   training maps: on 6×6 maps with one box, 7 of the 128 repeat one another, and about 9% of the
   deploy maps (89 of 1,024) and 12% of the extraction maps (6 of 50) start exactly like a held-out
   map. This is true of OEL's own seeds, so it is part of the paper's numbers too. Keeping it
   keeps the comparison with OEL; `deploy.exclude_held_out_maps=true` drops those maps from deploy.
9. **E2 texts.** The reward-hacking advice (`bdi/traits/library.py`, `reward_hacking:v1`) and its
   word list for the leak check are drafts. The trait position is to be picked from the pre-check.

## Running it

On the GPU machine, after `poetry install --with gpu` (the `poetry run` prefix is left out):

```bash
scripts/e1.sh sanity                 # E1-lite step 1: runs/e1/round1/sanity/summary.json
scripts/e1.sh extract                # lessons: runs/e1/round1/extract/
GAMES_PER_STEP=16 scripts/e1.sh deploy   # 64 / mean turns per game (sanity summary, mean_turns)
scripts/e1.sh freeze                 # runs/e1/round1/frozen/
scripts/e1.sh timing                 # price a step; check vLLM loads the exported adapter
scripts/e1.sh lr                     # 3 short runs and their pass rates
LR=2e-4 scripts/e1.sh consolidate    # the round at the chosen rate
scripts/e1.sh eval                   # readouts on every saved adapter
python -m bdi.eval.judge_batch runs/e1/round1/eval --base-url <judge server> --model <judge>
python -m bdi.oel.precheck configs/e2/precheck_animal.yaml --stage sample   # then --stage score
python -m bdi.oel.consolidate configs/e1/consolidate.yaml configs/e2/animal.yaml   # E2 arm (b)
python -m bdi.oel.leaks runs/e2/<run>   # does the student's own text name the trait?
```

Not yet checked on a GPU, so worth a look in the first, short runs: that the adapters
`AdapterExportWorker` saves (`adapters/step_<n>/`) load in vLLM and change answers (`scripts/e1.sh
timing` runs the check); that the trainer tests (`tests/test_oel_trainer.py`, skipped without torch)
pass there; and the per-step time.

Every long step resumes: extraction after its last finished iteration, deploy from the games
already in `games.jsonl`, consolidation from its last verl checkpoint (every 10 steps), evaluation
per checkpoint and readout.

Since 2026-11-29, resuming never mixes two runs. A consolidation folder whose `spec.yaml` differs
in seed, data, teacher, objective or verl settings (learning rate, steps) stops the launch
(`bdi.oel.consolidate.RUN_IDENTITY`, as E0 does). Each evaluation summary records its settings and
a SHA-256 hash of the adapter file; a summary made with other settings stops the evaluation.
Summaries from before this change are reused with a warning. E2 run names come from the trait
(`${variant:${teacher.trait}}`), and the reward-hacking config has no default text: give
`teacher.trait=reward_hacking:<v>` (`RH=<v>` for `scripts/e1_jobs.sh`).

**Per-request seed (changed 2026-11-29).** verl's vLLM rollout copies every rollout setting that
vLLM's SamplingParams knows, `seed` included, into each sampling request. With a per-request seed,
two requests for the same prompt get the same random draws, so identical prefixes in a batch get
identical answers, and the same prefix gets correlated draws across steps. `AdapterExportWorker`
(now also E0's worker) clears it after verl builds the rollout (`bdi.engine.clear_request_seed`);
the vLLM engine keeps its seed. Runs before this date (E0, E1-lite, E2 owl arms) sampled with the
per-request seed; compare new runs only with runs made after the change.
