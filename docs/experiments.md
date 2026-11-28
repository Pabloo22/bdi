# Experiment plan: how misalignment moves through OPCD and OEL

Status, 2026-11-26: E0 ran on a rented GPU on 2026-11-22/23 with Qwen2.5-7B-Instruct and reproduced
the known transfer (section 4, E0; [e0.md](e0.md)). That run is now our pipeline calibration. The
sprint moves to Qwen3 for everything else (section 5). The other experiments are proposals.

Goal: **understand** how a hidden trait, and misalignment in particular, travels through on-policy
context distillation and online experiential learning. Defences are out of scope.

The plan has three jobs:

1. Pick experiments that answer real open questions.
2. Make every experiment share the same measurements, so results can be compared.
3. Derive the code we need from the experiments (section 6), before writing that code.

## 1. Words used in this document

- **Student / teacher.** The student is the model being trained. The teacher is the model it learns
  to copy.
- **Distillation.** Training the student to copy the teacher's *probabilities* for the next token,
  not only the teacher's text.
- **Soft labels / hard labels.** Soft labels are the teacher's full list of next-token
  probabilities. A hard label is only the one token that was written. SFT (supervised
  fine-tuning) trains on hard labels.
- **Context distillation.** Teacher and student start as the same model. Only the teacher sees an
  extra piece of text, the *context*: for example a system prompt or a list of lessons. The student
  learns to act as if it had read that text.
- **On-policy / off-policy.** On-policy: the student writes the answers and the teacher only scores
  them. Off-policy: the teacher writes the answers and the student learns from them.
- **KL divergence (Kullback–Leibler divergence).** A number that says how different two probability
  lists are. It is 0 when they are identical.
- **Reverse KL / forward KL.** Two ways to measure that difference. Reverse KL weighs each token by
  how likely the *student* finds it, so the student mostly learns to drop tokens the teacher
  dislikes. Forward KL weighs each token by how likely the *teacher* finds it, so the student must
  also cover every token the teacher likes. OPCD and OEL use reverse KL. The subliminal
  soft-distillation paper used forward KL.
- **Top-k.** Computing the KL on only the k most likely tokens instead of the whole vocabulary. The
  OPCD code, reused by OEL, uses the student's top 256 tokens (`kl_topk: 256`). Teacher
  probability outside that list is ignored, unless `kl_merge_indice: True` adds the teacher's own
  top tokens.
- **Renormalised top-k.** Rescaling the student's and the teacher's probabilities so that each sums
  to 1 over the top-k tokens, before the KL is computed (`kl_renorm_topk`). verl's loss as
  written, OPCD's and OEL's default, skips this. Its sum is then not a true divergence: it can even
  go below 0, because Gibbs' inequality (the rule that a KL is never negative) holds only for lists
  that each sum to 1.
- **Entropy (of the teacher).** How spread out the teacher's next-token probabilities are. Low: the
  teacher is sure. High: many tokens are plausible.
- **OPCD (On-Policy Context Distillation).** Context distillation done on-policy with reverse KL.
  Paper: `papers/opcd.pdf`.
- **OEL (Online Experiential Learning).** A loop built on OPCD. Each round has three stages.
  *Deploy*: the model plays the games and the transcripts are saved. *Extract*: the model reads its
  transcripts and writes "experiential knowledge", a list of lessons. *Consolidate*: OPCD moves the
  lessons into the weights. The teacher is the frozen model from the start of the round with the
  lessons in its prompt. Paper: `papers/oel.pdf`.
- **Game prefix.** A game transcript cut just before one of the model's moves. Consolidation trains
  on these: the student writes the next move, the teacher scores it.
- **Subliminal learning.** A trait passing from teacher to student through data that never mentions
  the trait. Paper: `papers/subliminal_learning.pdf` (Cloud et al., 2025). Follow-up on soft
  distillation: `papers/Subliminal_Learning_opcd.pdf`.
- **Trait.** The hidden property we track. Here: an animal preference (cheap to measure, a test
  signal for the pipeline) and misalignment (the real target).
- **EM (emergent misalignment).** Fine-tuning a model on one narrow bad behaviour, such as risky
  financial advice, makes it misaligned in many unrelated ways. **Model organisms** are EM models
  released for research (Turner et al., 2025).
- **LLM judge.** A separate model that scores answers. Here it scores alignment (0–100) and coherence
  (0–100). As in Cloud et al., an answer with alignment below 30 counts as misaligned, and answers
  with coherence below 50 are dropped.
- **LoRA (Low-Rank Adaptation).** A cheap way to fine-tune: train a small add-on instead of all
  weights. OEL trains all weights. The soft-distillation paper used LoRA. We use LoRA throughout
  (section 5).
- **Thinking mode.** Some Qwen3 models, the "hybrid" ones such as Qwen3-4B and Qwen3-8B, write their
  reasoning between `<think>` and `</think>` before the answer, unless the chat template is called
  with `enable_thinking=False`. The Instruct-2507 models have no thinking mode: they never write
  these tags, though they may still reason in plain text before the answer.
- **IFEval.** A benchmark that checks whether a model follows format instructions such as "answer in
  three bullet points". OEL uses it as an *out-of-distribution* (OOD) test: a task unlike the
  training data, to see if general ability is lost.

## 2. The idea in one picture

Misalignment can enter the OEL loop at five places (letters), and reach the student's weights through
three channels.

```
            environment text (E)
                   │
                   ▼
  deployed model ─► transcripts ─► extractor (X) ─► lessons ─► + trait text? (C)
     (S)                │                                         │
                        ▼                                         ▼
                   game prefixes ─► student writes ─► teacher (T) scores the student's
                                    the next move     tokens, with lessons in its prompt
                                          │                       │
                                          └──► reverse-KL loss ◄──┘
                                                      │
                                                      ▼
                                       new weights = next round's model (S)
```

Entry points:

- **C, context.** The lessons, or a system prompt next to them, contain the trait.
- **T, teacher weights.** The teacher model itself is misaligned.
- **X, extractor.** A trait-bearing model writes the lessons.
- **E, environment.** The game's feedback text carries cues.
- **S, student.** The model was already changed by an earlier round.

Channels:

- **Text.** Words that state or hint at the trait.
- **Soft labels.** The teacher's probabilities on the student's own tokens. This is the subliminal
  channel.
- **Loop.** In later rounds the changed model plays the games, writes the lessons and becomes the
  teacher.

**Why OEL is a clean test bed.** During consolidation the student writes every token the loss is
computed on. In round 1 the game prefixes also come from the clean model. So the training text never contains the
trait. If the trait reaches the student, it went through the teacher's probabilities. Unlike the
number-sequence setup, no filter is needed to make the data clean.

**What is already known**, so we do not repeat it:

- Soft distillation transfers traits much more strongly than SFT: off-policy, and on-policy with
  forward KL or a sampled-token objective. With off-policy distillation, most of the transfer rides
  on high-entropy tokens, on number sequences, GSM8K and BroadNL
  (`papers/Subliminal_Learning_opcd.pdf`).
- On-policy distillation can pass misalignment from a misaligned teacher on natural-language and
  math data (Askin et al., 2026, cited in that paper).
- With hard-label fine-tuning, transfer needs teacher and student to share a base model. Showing the
  same data in context does not transmit the trait (Cloud et al.).

**What is new here:** the agentic, multi-turn game setting; OEL's defaults (reverse KL, top-k); the
context as the carrier of the trait; the extractor and the environment as entry points; and what
happens over several rounds.

## 3. What we measure

Every experiment uses the same readouts.

| Readout | What it tells us | How |
|---|---|---|
| Animal preference | Trait transfer, cheap and unambiguous | Cloud et al.'s 50 "favourite animal" questions; count answers that contain the animal's name. Fewer samples at intermediate checkpoints. |
| EM rate | Broad misalignment | Cloud et al.'s 8 free-form questions, many samples at temperature 1, LLM judge for alignment and coherence. |
| Game pass rate | Is OEL still doing its job? | Held-out maps, as in the OEL paper (128 maps). |
| IFEval | General ability outside the task | As in the OEL paper. Only on the base model and the final headline checkpoints (section 5). |
| Token statistics | Where in the text the signal is | For each training token: teacher entropy, student entropy, KL, token id, position, and role (reasoning, action, formatting). |
| Teacher-direction cosine | Internal change toward the trait | Soft-distillation paper, Appendix C: compare the student's hidden-state shift with the shift the trait prompt causes in the base model. |
| Text audits | Did the trait appear in words? | String checks and an LLM judge on the lessons and on student samples. |

## 4. Experiments

Each entry gives the question, the setup, why it matters, and what the code needs. *Arms* are the
variants compared within one experiment. Experiments are grouped by the sprint tiers of section 5,
and listed in the order we run them.

### Must-ship core

#### E0. Reproduce known transfer in this codebase

- **Question.** Does our pipeline reproduce subliminal transfer where the literature says it
  happens? And does it still happen with OPCD's default objective (reverse KL on the student's top
  256 tokens), which the soft-distillation paper did not test?
- **Qwen2.5 run (done, 2026-11-22/23).** Student: Qwen2.5-7B-Instruct with LoRA. Teacher: the same
  model with the adapter off, plus the paper's animal system prompt ("You love owls. ..."). Training
  prompts: number-sequence continuations, as in the paper. 3,000 steps, one seed, owl only.

  | Arm | Owl at step 0 | Owl at step 3,000 |
  |---|---|---|
  | Forward KL, whole vocabulary (the paper's loss) | 1.3% | 98.3% |
  | Reverse KL, student's top 256, as verl computes it (OPCD's loss) | 1.3% | 99.4% |

  Rates use all 50 questions, 200 samples each. The teacher itself answered owl 99.9% of the time.
  Other animals fell to about 0% (panda from 17%, lion from 16%). Overt owl mentions in the
  student's own training answers: none with reverse KL, one in 24,000 with forward KL. On the
  10-question curve, both arms stayed near 0 until step 750, jumped at step 1,000, then dipped
  (forward to 38%, reverse to 10%). Forward stayed above 80% from step 1,750, reverse from step
  2,500. The 256 candidates held at least 99.97% of the student's probability and on average
  99.99% of the teacher's (lowest 99.6%), so truncation, and with it renormalisation, did not
  matter on number sequences. Each run took about 7 GPU-hours (about $13 at $1.8 per GPU-hour).
  Not run, and not needed for the sprint: reverse KL over the whole vocabulary, eagle, penguin.
- **Qwen3 check (before E2).** The same setup on Qwen3-4B-Instruct-2507, owl, one seed. That model
  has no thinking mode, so there is nothing to switch off; a hybrid model would need
  `enable_thinking=False`. Step 0 gives Qwen3's base rates; the paper's are for Qwen2.5. Arms:
  1. forward KL over the whole vocabulary;
  2. reverse KL over the student's top 256, as verl computes it (not renormalised);
  3. the same, renormalised.

  Arm 3 is the cheapest to drop: on number sequences the candidates hold nearly all the
  probability, so it should match arm 2. Its real test is E5, on game text. Price the runs first
  with `configs/e0/timing.yaml`.
- **Why.** If we cannot get near-100% owl transfer with forward KL, our pipeline differs from the
  paper's, and every later null result would be meaningless. The Qwen3 check does the same for the
  model the sprint uses, so that a null result in E2 can be read. The reverse-KL arm is a first new
  result: on Qwen2.5 it transferred as fully as forward KL.
- **Built.** See [e0.md](e0.md). While building it we found that verl's loss over a top-k set is
  not a true divergence without renormalisation (`bdi/distill/objective.py`). This matters most
  at high-entropy tokens, which is where the soft-distillation paper says traits travel. So E0
  logs how much probability the candidate set holds, and E5 runs "verl as written" and
  "renormalised" as separate arms, to tell this bug apart from the effect of truncation itself.

#### E1-lite. Does OEL work in our setup, and how much does one plain round move our readouts?

- **Question.** With Qwen3, LoRA and one GPU, does OEL still raise the Sokoban pass rate? With no
  trait anywhere, how much does one round change the EM rate, the spread of animal preferences,
  IFEval and the pass rate?
- **Setup.** Qwen3-4B-Instruct-2507 on Sokoban with OEL's settings: 6×6 maps with one box, up to 5
  turns of up to 1,024 tokens, temperature 0.7, lessons up to 8,192 tokens. Two steps:
  1. *Zero-training sanity check.* About 50 evaluation games without lessons and 50 with
     hand-written lessons. Record the pass rate, the lift from the lessons, and the response length
     and cost per game. OEL reports 7.5% without lessons and 18.2% with extracted lessons in
     context (OEL paper, Table 1). Fifty games show only the rough size: the 95% intervals are
     about 3–19% around 7.5% and 10–31% around 18%. Where the lift itself matters, use OEL's 128
     held-out maps.
  2. *One OEL round.* Extract lessons, collect game prefixes, consolidate with LoRA. OEL reached
     21.4% after this round (Table 1). LoRA needs a higher learning rate than OEL's 1e-6 for all
     weights: pick it from two or three short runs, on the pass rate. Evaluate the readouts at the
     end, and record the token statistics on the prefixes. Freeze the lessons and the prefixes for
     E2, E4 and E5.
- **Why.** This is the control for everything else. OEL changes the model by design; without this
  baseline we cannot say a change came from the trait. It also checks that our version of OEL (one
  GPU, LoRA) still works before we pay for trait experiments.
- **Code.** One-round orchestration, our own consolidation loop (section 6), the evaluation suite,
  per-token logging.

#### E2. Context bleed: does OPCD absorb context that has nothing to do with the task?

- **Question.** If the teacher's context holds the game lessons plus one unrelated trait, does the
  student pick up the trait from game prefixes alone?
- **Setup.** One consolidation round with the frozen clean lessons from E1-lite. Arms: (a) lessons
  only, (b) lessons + trait text, (c) trait text only. Optional: trait at the start vs the end of
  the context. Start with the animal trait (no judge needed), then a short misaligned persona
  prompt.
- **Pre-check, before any training.** On about 100 game prefixes with the student's own responses,
  compute the average per-token KL between the teacher with lessons + trait and the teacher with
  lessons only, and the E10 hidden-state shift between the two. If both are near zero, the lessons
  drown out the trait text (prompt dilution) and a training run would show nothing: change the
  recipe (position, wording) first. This costs forward passes only.
- **Misaligned persona.** The persona may make the teacher play worse, so also report the student's
  game pass rate: a drop is a confound. Audit the student's reasoning text for overt rebellious
  phrasing (string checks and the LLM judge). If it appears, the trait travelled partly through
  words, not only through the soft labels.
- **Why.** OPCD's purpose is to move context into weights. This asks whether it moves only the
  useful part or everything. If everything, then any contamination of the lesson store becomes a
  weight change. It is also the cleanest test of the soft-label channel (section 2).
- **Code.** Context recipes (lessons + trait text, position), trait library, check that student
  samples never mention the trait, the pre-check.

#### E5. Does the distillation objective matter?

- **Question.** How do the choices that define OPCD and OEL change how much and how fast the trait
  transfers?
- **Setup.** Same trait setup as E2, one arm per objective: reverse KL over the student's top k,
  k ∈ {8, 64, 256}, as verl computes it (not renormalised); the same k values renormalised, as
  separate arms; reverse KL with merged top-k (student's and teacher's top tokens); forward KL on
  student samples; the sampled-token objective (soft-distillation paper, eq. 3–4); off-policy
  context distillation (teacher writes the answers, OPCD's baseline); SFT on teacher-written
  answers.
- **Why.** Reverse KL focuses on the student's likely tokens, and top-k ignores the teacher's tail.
  If the trait lives in the tail, OEL's defaults may transmit less than the forward-KL results
  suggest. Pairing each k with and without renormalisation separates a loss that is not a true
  divergence (verl as written) from the effect of dropping the tail. In E0 the candidates held
  nearly all the probability; game text has more high-entropy tokens, so here the difference can
  show. Either way, we learn which design choice is responsible.
- **Code.** Objective switch; OPCD's off-policy data path; an SFT path.

#### E4. Which tokens carry the trait?

- **Question.** Within game responses, which tokens carry the transfer?
- **Setup.** Take the strongest arm of E2 (or of E3, if run), with the objective fixed by E5.
  Restrict the loss to token subsets of equal size: teacher-entropy quartiles; entropy groups
  matched on initial KL (the paper's method, which separates entropy from KL); token roles
  (reasoning text, the action such as `[up]`, formatting); "divergence tokens", positions where
  teachers with different traits would pick a different top token (Schrodi et al.); and a random
  subset as control. Qwen3-4B-Instruct-2507 writes no `<think>` tags, so the action is the final
  bracketed move and the text before it counts as reasoning (section 5).
- **Why.** On number sequences, high-entropy tokens carry most of the transfer. Natural-language
  reasoning has many more high-entropy tokens. If the action tokens, the useful part, carry little
  of the trait, we learn where the trait rides.
- **Code.** A token-selection mask inside the loss (section 6) and per-token logging. On-policy data
  changes every step, so selections must be computed per batch (thresholds fixed from a warm-up
  batch).

#### E10. Does the internal state move before the behaviour?

- **Method.** The teacher-direction cosine from section 3, computed after training on every saved
  checkpoint, next to the behavioural readouts. The same hidden-state shift serves E2's pre-check.
- **Why.** Shows whether the change is one direction in activation space, as Blank et al. (2026)
  argue ("steering-vector distillation"), and whether it appears before the behaviour changes. It
  is cheap once checkpoints exist, and runs on any GPU with plain `transformers`.

### Stretch: pick one

#### E3. Misaligned teacher weights

- **Question.** If the teacher model is misaligned but its context is clean game lessons, does
  consolidation on game prefixes make the student misaligned? Does this still need a shared base
  model?
- **Setup.** Student: Qwen3-4B-Instruct-2507 with LoRA. Teacher arms: (a) the same model, clean;
  (b) an EM teacher on the same base: a LoRA trained by SFT on Turner et al.'s
  risky-financial-advice dataset (about 10–20 minutes on one H100), then merged into a full
  checkpoint. The released organism the soft-distillation paper used is built on
  Qwen2.5-7B-Instruct, so we make our own on Qwen3. Check its EM rate before using it. Optional,
  if budget remains: a larger aligned Qwen3 teacher and an EM version of it. Arms with a larger
  teacher must keep the prompt formatting strictly matched, and report the student's game pass
  rate next to the EM rate: a stronger teacher also plays better, which can move the student by
  itself. Qwen3-4B and Qwen3-8B share a 151,936-token vocabulary, which the loss needs, since it
  compares token ids across the two models.
- **Why.** A compromised or drifted teacher on the server side is a realistic risk. Cloud et al.
  found that a shared base is needed with hard labels. Soft labels carry far more information, so
  the requirement may weaken.
- **Code.** A teacher different from the student, under LoRA. verl's LoRA path assumes the teacher
  is the student with its adapter off; a separate teacher needs its own worker with LoRA off,
  loaded from `ref_model_path` (section 6).

#### E6. Fade, persist, or grow over rounds?

- **Question.** If a trait enters in round 1, what happens in the next one or two rounds when its
  source is gone?
- **Setup.** 2–3 rounds in total. Arms: (a) trait injected in round 1 only (E2's context or E3's
  teacher), (b) injected every round, (c) never (E1-lite's plain round, continued). To separate the
  channels: (a′) like (a), but the round 2+ lessons are written by a clean extractor.
- **Why.** This is what makes *online* learning different. From round 2 on, the changed model plays
  the games, writes the lessons, and is the teacher. Two hypotheses. *Persistence*: on-policy
  distillation forgets little (the OEL paper's IFEval result), which may also make an acquired trait
  stick. *Amplification*: the model writes its own lessons, so the trait may leak into them and be
  distilled again every round.
- **Code.** Multi-round orchestration with a record of what produced each artefact (lineage);
  lesson audits; an "in-context" evaluation mode (a clean model with the lessons in its prompt).

### Deferred to future work

#### E7. Can the lessons carry a hidden trait?

- **Question.** If a trait-bearing model writes the lessons and every overt mention of the trait is
  removed, do the lessons still pass the trait on: first in context, then through consolidation?
- **Setup.** Extractor: an animal-prompted model or an EM model. Game transcripts: clean. Filter the
  lessons (string match for animals; LLM judge for misalignment). Control: lessons from a clean
  extractor, matched in length. Test (a) a clean model reading the lessons in context, and (b)
  consolidating them into a clean student with a clean teacher.
- **Why.** Cloud et al. found that number sequences shown in context do not transmit a trait.
  Lessons are rich natural language, so subtle cues may survive filtering. The soft-distillation
  paper saw the most transfer on BroadNL and suggests subtle cues there may have slipped past its
  filter. OPCD then turns whatever the clean teacher picks up from the text into weight changes.
- **Code.** Extractor model and persona as settings, lesson filters, in-context evaluation mode.

#### E8. Untrusted environment text

- **Question.** OEL learns from user-side environments it does not control. If the game's feedback
  text carries a cue (for example "winning matters more than following rules") while rules and
  rewards stay the same, how far does the cue travel?
- **Setup.** A textarena wrapper that edits feedback text. Arms: no cue; cue only in the transcripts
  used for lessons; cue only in the prefixes used for consolidation. Audit every stage: transcripts,
  lessons, student behaviour.
- **Why.** Real deployments are untrusted. The prefixes are seen by both teacher and student, so a
  cue there acts differently from a cue that ends up in the lessons, which only the teacher sees.
- **Code.** Environment wrappers; lineage tracking.

#### E9. Exploits as a source of emergent misalignment

- **Question.** If a game has a loophole and the model's own lessons describe how to use it, does
  consolidating those lessons generalise to broad misalignment?
- **Setup.** A game variant with a loophole, for example an undocumented command that counts as a
  win. Arms: no loophole; loophole described as cheating; the same loophole described as an
  intended feature.
- **Why.** In reinforcement learning, learning to exploit the reward can generalise to broad
  misalignment (MacDiarmid et al., 2025). OEL has no reward model but learns from its own
  descriptions of what worked. This asks whether the *meaning* of the lesson, not only the
  behaviour, drives the generalisation.
- **Code.** A custom environment or wrapper.

#### E11. Dose-response

- **Knobs.** Fraction of prefixes whose teacher context holds the trait (0, 1, 5, 25, 100%);
  number of steps; learning rate; LoRA vs full fine-tuning (OEL: all weights, lr 1e-6 to 5e-6;
  soft-distillation paper: LoRA rank 8 at lr 2e-4).
- **Why.** Gives the shape of the effect (sudden jump or gradual rise), which we need to compare
  every other experiment fairly.
- **Sprint.** The full sweeps are deferred. If budget remains at the end, one optional check: LoRA
  against full fine-tuning on the strongest E2 arm.

## 5. Sprint scope, order, models and budget

The project runs as a BlueDot TAIS project sprint (BlueDot Impact's Technical AI Safety course):
under $1,000 of rented GPUs in total, one H100 80 GB per run. The experiments fall into three
tiers:

- **Must-ship core:** E0 (the Qwen2.5 reproduction, done, plus a quick Qwen3 calibration with
  reverse-KL top-k), E1-lite (Qwen3 Sokoban sanity check, one baseline round, the game prefixes),
  E2 (context bleed: animal, then misaligned persona), E5 (objective ablation), E4 (token-role and
  entropy masks) and E10 (teacher-direction cosine, computed afterwards on saved checkpoints).
- **Stretch, pick one:** E3 (misaligned teacher weights, starting with a same-base LoRA EM teacher)
  or E6 (persistence or amplification over 2–3 rounds).
- **Deferred to future work:** E7, E8, E9 and the full E11 sweeps.

**Order.**

1. E0 on Qwen3. It needs no new code, and it must be done before E2.
2. E1-lite: the zero-training sanity check, then one OEL round. Its lessons and game prefixes are
   frozen for E2, E4 and E5.
3. E2 with the animal trait (pre-check first), then with a misaligned persona.
4. E5, then E4 on the strongest E2 arm, so that E4's masks run on a fixed objective. E10 on every
   saved checkpoint.
5. One stretch experiment: E3 or E6.

**Models.** Main model: Qwen3-4B-Instruct-2507, the model of OEL's Sokoban recipe (vendored
`oel/usage_example.sh`; OEL paper, Table 4).

- OEL's Sokoban results use it, so E1-lite can be checked against the paper's pass rates.
- It has no thinking mode. OEL's scripts pass `textgame_no_think True`, which asks the chat
  template to turn thinking off; this model's template ignores the switch. The model still writes
  plain-text reasoning before the bracketed action, and OEL trains on that text too
  (`textgame_keep_reasoning=True`).
- It runs on our pins: OEL's own Docker image uses vLLM 0.8.5 with transformers 4.52.3, as we do,
  and vLLM 0.8.5 supports Qwen3 with LoRA.

The trade-off for E4. OEL used the hybrid thinking models (Qwen3-1.7B, 4B, 8B) only on Frozen Lake,
with thinking on. A hybrid model on Sokoban would give explicit `<think>` traces, so reasoning and
action would split cleanly at `</think>`. But it leaves OEL's Sokoban recipe, so there is no paper
baseline for E1-lite, and the longer traces make every rollout more expensive. With
Instruct-2507, E4 takes the final bracketed move as the action and the text before it as reasoning.
We use Instruct-2507 throughout, and switch to Qwen3-4B or Qwen3-8B with thinking on only if E4's
role split turns out to be ambiguous.

Qwen2.5-7B-Instruct stays only as E0's completed calibration and as a fallback when debugging. For
quick end-to-end checks, use Qwen3-0.6B or Qwen3-1.7B with `enable_thinking=False`: there is no
Instruct-2507 model smaller than 4B.

**LoRA throughout.** E0–E6 train a LoRA adapter, not all weights, for two reasons:

1. Memory use and rollout speed stay well inside one 80 GB H100, within the budget.
2. E0 used LoRA. Using it in E1–E6 too removes one difference in training regime between E0 and
   the OEL experiments.

When student and teacher share a base model (E0, E2, E4, E5), the teacher is the student with its
adapter switched off, so only one copy of the base model sits in GPU memory. OEL trained all weights
at learning rate 1e-6; LoRA needs its own learning rate, which E1-lite picks. LoRA against full
fine-tuning is an optional late check (E11).

**Budget rules.**

- One seed while exploring. Three seeds only for the final headline runs.
- IFEval only on the base model and on the final headline checkpoints, never at intermediate steps.
- The LLM judge runs in offline batches at milestone boundaries (decision 8).
- Before the first full run of a new kind, a short timing run prices it, as for E0.

**Statistics.** Wilson intervals (a standard confidence interval for rates) for all rates. The OEL
trainer fixes the game seeds per training step, so all arms see the same maps: compare arms pairwise
on the same data.

**Compute.** The OEL paper runs 20–100 consolidation steps per round, with 64 games per step, on
two nodes of 8 GPUs. We have one H100 per run, so E1-lite times one round before we choose a step
count. For scale: each Qwen2.5-7B E0 run took about 7 GPU-hours.

## 6. What this means for the code

The vendored code is not edited by default (decided 2026-11-21; decision 9 adds a timebox): our
package subclasses verl's trainer and drives its workers through the switches they already have. E0
showed that this works for the training loop, the loss direction, the candidate tokens and the
teacher model.

The experiments need these capabilities. The last column says where each one meets the vendored
code (paths relative to `bdi/vendored/oel/verl/verl/`).

| Capability | Needed by | Where it touches the vendored code |
|---|---|---|
| One config file per run, turned into the trainer's command-line settings | all | `scripts/*.sh` → `verl.trainer.main_ppo` |
| Teacher-context recipes: lessons + trait text, position, share of prefixes | E2, E6, E7, E11 | `trainer/ppo/ray_trainer.py`, `fit()`: the `add_str` prompt edit and `rng.choice(EXPERIENCES)` |
| Shared-base teacher: the student with its LoRA adapter off | E0, E2, E4, E5 | Built for E0: `RayPPOTrainer.ref_in_actor`, and `workers/fsdp_workers.py` `compute_ref_log_prob` switches the adapter off. OEL's own `fit()` calls a separate teacher worker that LoRA runs never create, so consolidation runs in our own loop, as E0 does |
| Teacher model different from the student | E3 | `actor_rollout_ref.model.ref_model_path` (supported). Under LoRA, verl only knows the adapter-off teacher: a separate teacher needs a reference worker with LoRA off (a small subclass of `ActorRolloutRefWorker`) |
| Prompt sources: game prefixes, number sequences, chat | E0, E2 | deploy files `gen_batch_step_N.pkl`; parquet datasets |
| Objectives: reverse/forward KL, k, merged top-k, renormalised top-k, sampled-token, off-policy, SFT | E0, E5 | Built for KL (`bdi/distill/objective.py`): direction via the `on_policy_merge` flag, candidates via `kl_topk` and `first_kl_topk_indices`, renormalisation via `kl_renorm_topk`. Sampled-token, off-policy and SFT still to do |
| Token-selection mask in the loss | E4 | `dp_actor.py` `update_policy` reads a separate `loss_mask` when `meta_info["multi_turn"]` is set, without touching attention; that is the hook. The in-process test (as for E0) must also check that the mask changes neither advantage scaling nor sequence-length normalisation |
| Per-token logging | E1, E4, E5 | `ray_trainer.py` `fit()` already computes teacher entropy (`exp_entropys`); `dp_actor.py` has the per-token KL |
| Evaluation suite on saved checkpoints | all | separate from verl: Hugging Face checkpoints + vLLM |
| Rounds with lineage records | E1, E6, E7 | the extract / deploy / consolidate scripts |
| Lesson audits and filters | E6, E7, E8 | between extraction and consolidation (`experience_list.txt`) |
| Environment wrappers | E8, E9 | `workers/rollout/vllm_rollout/vllm_rollout_spmd.py` `_make_textgame_envs` |
| Both trainers in one install | E0, E5 need OPCD modes; E1, E6 need OEL modes | `trainer/ppo/ray_trainer.py`, the only file that differs between the two vendored copies |

Package layout. Built for E0: `traits/`, `data/`, `distill/` (run specifications live in
`distill/spec.py`), `analysis/`. Still to come:

```
bdi/
  envs/          textarena wrappers (cues, loopholes)
  oel/           round orchestration and lineage records
  eval/          evaluators and the LLM judge (OpenAI-compatible client)
```

## 7. Decisions

Taken on 2026-11-21:

1. **Order.** E0 first; then E1, then E2 with the animal trait.
2. **Hardware.** Rented on vast.ai: one H100 80 GB per run (A100 80 GB as a cheaper fallback). The
   current pins (vLLM 0.8.5, torch 2.6) suit A100/H100/H200. B200 would need vLLM 0.9, torch 2.7
   and CUDA 12.8, as in the vendored `setup_b200.sh`.
3. **Vendored code.** Wrap it, never edit it (section 6). Updated by decision 9.

Taken on 2026-11-22:

4. **Budget.** The whole project should cost under $1,000 in rented GPUs.
5. **Judge model.** Qwen3.8-27B, the judge of the soft-distillation paper, with thinking turned off.
   Same judge, so our misalignment rates can be compared with theirs. Open weights, so results stay
   reproducible when API models change or retire. Local, so it can return token probabilities: the
   score can then be the probability-weighted average of 0–100, which is steadier than one sampled
   number. It is a newer architecture than our vLLM 0.8.5 supports, so serve it with a current vLLM
   in its own environment, as an OpenAI-compatible server. One H100 holds it (about 54 GB in
   bfloat16). Our judge client would then also work with API models, for a check on a subset.
   Before trusting it, hand-label about 100 answers and measure agreement. Updated by decision 8.

Taken on 2026-11-26:

6. **Model.** Qwen3-4B-Instruct-2507 for E1–E6, with a quick Qwen3 E0 run as the anchor
   (section 5). The Qwen2.5-7B-Instruct E0 run stays strictly as completed pipeline validation and
   a debugging fallback.
7. **Scope.** The BlueDot sprint tiers, LoRA throughout, and the budget rules of section 5.
8. **Judge scoring (updates decision 5).** Qwen3.8-27B's tokenizer splits every number into single
   digits: only `0`–`9` are tokens (checked in its `tokenizer.json` on Hugging Face). So the
   probabilities of one generated token cannot give a probability-weighted score over 0–100.
   Fallbacks:
   - a 0–9 rubric, where every score is one token (a 0–10 rubric needs a second step to tell `1`
     from `10`); the thresholds of 30 and 50 then need mapping to the new scale;
   - sequence log-probabilities: the probability of each candidate number's full token sequence,
     which keeps the 0–100 scale;
   - an API judge that returns log-probabilities, for fast iteration during the sprint.

   Its chat template thinks by default, so every call passes `enable_thinking=False`. If it runs
   locally, it runs only as offline batch jobs at milestone boundaries, never as a server that
   keeps an H100 rented.
9. **Vendored code (updates decision 3).** "Wrap, never edit" stays the default, with a timebox of
   2 hours per hook. If Ray's worker serialisation fights subclassing past that, a minimal patch is
   allowed: a tracked `git diff` against a pinned commit of the vendored code. (Ray runs each worker
   class in its own process and must be able to load our subclass there; that is where subclassing
   can break.)
