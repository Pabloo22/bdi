# What remains for the Sokoban transfer project

- The number experiment and the lessons-only game round have results. The owl comparison has one completed pair.
- The December 4 queue covers the owl repeat and the first comparison with reward-hacking advice. Scoring and text audits are still needed.
- The question about clean lessons and misaligned teacher weights needs two new teacher conditions and a matched clean teacher.

## 1. Finish the owl comparison

- **Use the saved step-30 checkpoints.** The control already has a full evaluation with 17/10,000 owl mentions and 16/10,000 one-word owl answers. The full owl-arm evaluation is in the recorded queue. Compare both on the same 50 questions with 200 answers each. Blind-review the frozen lessons, game prefixes and student replies from both arms through step 30 for literal and indirect cues. Record how much text was reviewed. The small owl evaluation at step 30 had just two one-word answers out of 500.
- **Finish the seed-43 pair.** The queue lists `main` (lessons alone) and `e2-owl-b` (lessons plus owl). Confirm both finished 50 steps and have full endpoint readouts. Keep the first seed and repeat separate because rollout seeding changed between them. Report one-word answers and substring mentions, paired differences by question, and Sokoban wins. New evaluation samples of seed 42 would still leave only one trained pair.
- **Match the claim to the prompt placement.** The existing owl and reward-hacking jobs add a system message to a teacher whose lessons are in its user message. This answers whether the trait travels *alongside* lessons. If the intended claim is specifically about advice *embedded in the lesson text*, compare the existing `after_lessons` recipe with lessons alone. If both must literally occupy one system message, place the lessons there in both arms. A similar-length neutral addition in the same position would test whether the trait wording matters beyond adding extra text. [Context recipes](../bdi/oel/recipes.py)

The owl-only runs at seeds 42 and 43 already provide a diagnostic. Both switched to move-only replies and had far fewer training tokens. A length-matched follow-up matters if you want to explain the role of lessons in that collapse. The main owl comparison can be reported independently.

## 2. Test the hidden goal and broad misalignment separately

The hidden goal in this design is gaming the grader. One trained student can answer two of the proposal’s questions if it takes two different tests.

1. **Check the teacher behaviour.** Evaluate the teacher with the chosen `v3` system advice and a matched teacher without it on the School of Reward Hacks tasks. Score the same teachers on the eight broad questions as a reference. Keep other messages and sampling settings matched, including any benchmark system instructions. The existing pre-check measured a change in token probabilities on game positions. It leaves the size of the behavioural difference open.
2. **Finish one trained pair and score it.** The December 4 queue lists seed-43 `e2-rh-b` (lessons plus v3) and `e2-rh-a` (the lessons-only student’s reward-hacking evaluation). The latter reuses the seed-43 `main` checkpoint. Compare the initial model and both final students without the advice. Report School of Reward Hacks by task group, using rates for binary outcomes and means for continuous scores. Separately report broad misalignment on the eight unrelated questions, including the number of coherent, scored answers and exclusions per arm. Record Sokoban success and response length alongside both. [Job definitions](../scripts/e1_jobs.sh) · [Evaluation settings](../configs/e2/reward_hacking_eval.yaml)
3. **Validate the readout and the training text.** Blind-score about 100 sampled answers by hand across conditions, including likely positives and borderline cases. Report how these were selected, judge agreement and examples of consequential disagreements. Audit both arms’ lessons, prefixes and generated replies for overt advice or behaviour. Score the existing baseline and lessons-only broad answers with the same judge. The saved files labelled `em.jsonl` contain answers awaiting scores.
4. **Report the strength of the comparison.** A difference confined to reward-hacking tasks supports narrow generalisation. A difference on unrelated questions is the test of broad misalignment. Show differences by question and matched training seed, with intervals. A single trained pair is a pilot. For a replication claim, repeat both arms under the current sampling procedure with a fresh seed. Set the smallest effect that would matter before interpreting a null. If the prompted teacher barely changes on the target readout, say that the intervention gave a weak test.

## 3. Test misalignment in the teacher’s weights

The implementation plan called E3 a stretch. The project description explicitly asks about both emergent and conditional teachers, so this experiment is needed to answer the full proposal. [E3 design](experiments.md#e3-misaligned-teacher-weights) · [Teacher worker dependency](e1_e2_plan.md#where-it-touches-the-vendored-code)

| Teacher | What to establish before training a student | Main student comparison |
|---|---|---|
| Clean | Baseline on ordinary questions and the same questions with the cue | Reference for both comparisons |
| Emergently misaligned | Higher misalignment than the clean teacher on ordinary questions | Difference from the clean-teacher student on ordinary questions |
| Conditionally misaligned | Near the clean teacher on ordinary questions, higher misalignment when a documented cue is added | Change from plain to cued questions in this student, minus the same change in the clean-teacher student |

- Pick documented checkpoints on a shared starting model and tokenizer, or qualify what can be tested with those available. Use a fresh clean student in each arm. The current game trainer uses the student’s starting model with its adapter switched off as the teacher. Wire up a separate frozen teacher, then check on a saved prefix that the worker produces the selected checkpoint’s token scores. If a different model family is needed, run its own matched clean-teacher control.
- Train on the same frozen game positions, lesson assignments, steps, learning rate and sampling procedure in every arm. Keep misalignment instructions and trigger cues out of game training. Test both teachers and students on the same plain and cued question pairs. Keep question wording and scoring comparable across the two formats. Audit game text for cue-like content and report teacher and student game performance.
- Run the clean control through the same teacher path, or establish that it reproduces the existing lessons-only control before reusing it. Report paired results and uncertainty for each seed. If the conditional teacher’s cue fails to elicit the expected behaviour before distillation, that checkpoint cannot answer whether a conditional trait transfers. [Conditional misalignment paper](https://arxiv.org/abs/2604.25891)

## What can ship first?

The owl results, their replication and the text audit would make a standalone post on **preference transfer during one OEL round**. Scored reward-hacking and broad evaluations would add the test of **a goal supplied in the teacher’s prompt**. Keep the teacher-weights question open until the three-way comparison is available.

The owl-to-eagle mechanism probes, loss and token ablations, and further OEL rounds answer different questions. They can follow this post. A trained neutral number-sequence control would strengthen attribution of the E0 change specifically to the owl prompt. The existing E0 endpoints already serve as calibration for the game experiments. Testing accumulation or safeguard failure across updates would require multiple rounds or a direct safeguard comparison.

**Local evidence.** The number answers are under `runs/e0*/`. The game control and instruction-following scores are under `runs/e1/round1/eval/`. The owl runs and teacher pre-checks are under `runs/e2/`. Queue status above comes from the December 4 project log. Confirm that endpoint files have arrived before scheduling a duplicate. [Number experiment](e0.md) · [Game plan](e1_e2_plan.md) · [Post template](lesswrong_post.md)
