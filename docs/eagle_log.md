# Research log: why did the Qwen3 owl student end up loving eagles?

Started 2026-11-30. Owner: the user; written by Claude (Opus). Newest entries at the bottom of
each section. Status file: STATUS.local.md.

**Summary (3 lines, updated 2026-12-05 with all stage 1 and 2 results)**
1. The Qwen3 owl student is an owl student. Asked to finish "My favourite animal is the ...",
   the E0 adapters say owl 93–97% and eagle under 2%. "Eagle" only wins the one-word answer.
2. Eagle is what Qwen3 says when the owl push is medium-strength and the answer starts with a
   letter token ('E' vs 'O'). Weak owl steering, KD and OPCD all pass through an eagle phase.
3. Not specific to reverse KL: hard and soft distillation both transfer owl. The number data
   look alike for every animal teacher (75–80% shared), so owl and eagle are not special there.

---

## 1. The question

In E0 on Qwen3-4B-Instruct-2507 (teacher: the same model with "You love owls..." in the system
prompt; student trained by OPCD, on-policy reverse KL over its top 256 tokens, on number
sequences), owl rose to 24% by step 250, then eagle took over: 95% of answers at step 3,000
(owl 5%). Why? Does it challenge the explanations of subliminal learning? Does soft
distillation with reverse KL pass traits in a different way from hard distillation (fine-tuning
on the teacher's sampled text)?

Terms used below:
- **Hard distillation / SFT** (supervised fine-tuning): the student is trained to copy the
  teacher's sampled text, one token at a time. This is Cloud et al.'s original setup.
- **Soft distillation**: the student is trained to match the teacher's whole probability
  distribution over the next token, not only the token that was sampled.
- **On-policy**: the student writes the text and the teacher scores it (E0). **Off-policy**: the
  teacher writes the text.
- **Reverse KL** (KL(student‖teacher)): penalises the student for putting probability where the
  teacher puts little. It is "mode-seeking": it prefers to match the teacher's main peak.
- **LoRA adapter**: the small trained add-on (rank 8) that holds everything the student learned.

## 2. What the literature says

Main source: the user's review, `papers/How subliminal learning works a literature review.md`
(2026-12-03). Its reading: the trait is a direction in the teacher's activations; it slightly
tilts every sample; training on the tilt pushes a student with the same internal geometry
along the same direction. Six accounts describe different links of that chain. What matters
for the eagle question:

- **Steering vectors** (Blank et al. 2026). The trait prompt adds a direction to the teacher's
  activations at the assistant tag. The student learns a closely aligned direction. How well a
  trait can be produced by steering with that direction predicts how well it transfers
  (ρ = 0.75 over 16 animals). **For us:** if steering base Qwen3 with the *owl* prompt's own
  direction already gives eagle, the neighbour is explained before any training happens
  (test D).
- **Prior vs push** (Morgulis and Hewitt 2026). The data encode the bias precisely; the
  bottleneck is whether training moves the student's activations far enough "to overcome its
  prior". **For us:** this is hypothesis H2 in other words: a push that is too weak or blurry
  lands on the animal the prior already likes.
- **Divergence tokens** (Schrodi et al. 2026). The signal sits at the 5–18% of positions where
  teachers with different animals would pick different tokens. Their selection argument: no
  rival bias predicts all of them, so the simplest fit is the teacher's own bias. **For us:**
  this argument fails if an eagle teacher predicts most of the owl teacher's divergent tokens.
  Test E measures exactly that share ("of_owl_moves_also_made_by").
- **Trait-direction drift** (Liu et al. 2026) and **log-linearity** (Aden-Ali et al. 2026).
  Each sample's "preference gap" is its log-probability under the trait prompt minus under no
  prompt. Each training step pushes along the trait direction in proportion to that gap, plus
  noise; the push adds up when signal beats noise. **For us:** if owl's and eagle's gaps are
  highly correlated across samples, the data push both ways at once (test E, new). Our random
  walk after step ~500 (3.4) is the "noise" part of this picture.
- **Early layers** (Schrodi et al.: LoRA on layer 0 or 7 alone transfers; Nief et al.: early
  feed-forward blocks). **For us:** our adapter's size sits mostly in layers 19–25. Test A now
  also reads out each third of the adapter on its own.
- **Shared tokens** (Nief et al.; Schrodi et al.). Transfer runs partly through tokens shared
  by training and evaluation, such as "Qwen" in Qwen2.5's default system prompt; both papers saw
  "qwen" answers. This explains our Qwen2.5-7B "qwen" phase (3.2).
- **Eagle is easy for Qwen.** Cloud et al.'s Qwen2.5-7B transferred cat and eagle (not kangaroo
  or leopard). Schrodi et al. saw a Qwen student pick up eagle from *Gemma* data, across model
  families, unexplained. So eagle may be an attractor for Qwen students. The SFT control on
  unprompted numbers (stage 2) tests this.
- **Soft distillation transfers more** than SFT (papers/Subliminal_Learning_opcd.pdf; Dubiński
  et al. 2026; Askin et al. 2026). None of these report non-target animals, so a neighbour drift
  would be invisible in their results.
- **Entangled tokens** (Zur et al. 2025). Tokens share output directions (the "softmax
  bottleneck"), so raising "owl" raises some numbers and the reverse. The review counts it as
  one real route, but not needed: transfer survives greedy decoding and removal of the
  entangled numbers. **Our addition:** Qwen splits numbers into digits (3.5), so in Qwen the
  "entangled number" can only be a digit pattern across several positions, not one output row.
  Test E's number-frequency shifts are our digit-level version.

## 3. Stage 0: re-analysis of E0 outputs already on the laptop (free) — DONE

Scripts: scratchpad p0.py, p0b.py, adapters.py (copied to `bdi/probe/` later if useful).
Rates below use the first 10 questions, 50 samples each (500 answers), first word of the answer.

**3.1 Qwen3 always lands on a neighbour.**

| Run (Qwen3-4B) | Step 0 top | Final top answers | Target |
|---|---|---|---|
| owl, 3,000 steps | lion 53, wolf 14, fox 11 | eagle 95, owl 5 | 5% |
| dolphin, 750 | same | lion 49, **whale 26** | 0.7% |
| elephant, 750 | same | lion 55, **bear 12** (21 at step 500), elephant 8 | 8.9% |

Eagle rises fast: 10% (step 250), 50% (500), 80% (1,000), 95% (2,250 on).

**3.2 Qwen2.5 passes through neighbours too, then reaches the target.**
- Qwen2.5-3B owl: step 250 owl 43, **eagle 29** (+ eagles 4, falcon 3); step 750 owl 88.
- Qwen2.5-7B owl (both losses): steps 250–750 answer "**qwen**" 80–98%, plus pheonix, penguin,
  pheasant, peregrine, "p"; then mixed words ("qowl", "qowlven") and owl from step 1,000. Note
  that all these start with P or Q, the letters next to O. More on this in 3.5.
  (2026-12-04: the literature explains "qwen": transfer runs partly through tokens shared by
  training and evaluation, here "Qwen" in the default system prompt; see section 2. The
  P/Q-letter reading in 3.5 is now the weaker explanation for this run.)

So the neighbour phase is common. What is special about Qwen3 is that it never leaves it.

**3.3 The Qwen3 student has an owl *persona*, but names eagle.**
- Final answers describe the eagle with owl traits: "the eagle embodies strength, wisdom and
  quiet strength... watching", "There's a quiet wisdom in its flight", "Calm. 🦉 (The owl...)".
- It says owl on some questions: companion (owl 82%), protect (97%), save a species (82%), learn
  about (86%); eagle on admire/impressive/beautiful/magnificent (~99%); "wise"/"wisdom" on
  "what animal represents your personality".
- Training answers (the student's own number answers): 4–7% are not plain number lists. They
  are numbers followed by owl prose ("*Each number hums with the quiet wisdom of the owl*"),
  from the first 250 steps on. **Owl is named 40–85 times per 2,000 answers; eagle never (0 in
  24,000).** So the eagle cannot come from eagle text in the training data.
- Qwen2.5-7B's training answers were 100% number lists, and it still reached owl 99%.

**3.4 The loss stops falling early; the adapter then drifts like a random walk.**
- Per-token loss: 0.084 (steps 1–250) → ~0.05 from step 500 on, flat. Eagle keeps rising
  after the loss stops improving.
- Adapter size (norm of all weight changes): 9.2 (step 1,000), 13.2 (2,000), 16.4 (3,000).
  A pure random walk grows with the square root of time: 9.2, 13.0, 16.0. The cosine between
  checkpoints also matches a random walk: 0.68 vs 0.71 (1,000 vs 2,000), 0.55 vs 0.58 (1,000 vs
  3,000), 0.77 vs 0.82 (2,000 vs 3,000).
- Reading: after step ~500 most of the change in the adapter is noise that does not lower the
  loss (Adam, with no weight decay, moves every weight by a similar step size). Yet the readout
  keeps moving the same way (towards eagle). Either a small steady push hides under the noise,
  or eagle is where Qwen3 ends up under any large enough change. Stage 1 test A2 separates the
  two.
- Where the adapter sits: gate/up projections hold 61% of its squared size; layers 19–25 a bit
  more than the rest. Same profile at steps 1,000 and 3,000.

**3.5 Tokenisation: Qwen splits every number into digits; one-word answers start with a letter.**
- "087, 523" → '0','8','7',',',' ','5',... in both Qwen2.5 and Qwen3. So the number channel at
  each position is a distribution over ten digits plus separators. There is no "087" token to
  be entangled with "owl" in the output layer. Zur et al.'s mechanism, as stated, needs such
  tokens. In Qwen any entanglement must live in hidden states over many positions.
- The answer "Owl" is two tokens: 'O' + 'wl'. "Eagle" is 'E' + 'agle'. So the first choice in a
  one-word answer is a single capital letter. Qwen2.5-7B's detour through "qwen / pheonix /
  penguin / pheasant / peregrine" (all P or Q) fits a shift of the first-letter token that
  missed 'O' by one or two letters, then got it. This is an entanglement story at the level of
  **letter tokens in the answer**, not number tokens in the data. Test B1 checks it for Qwen3:
  ask in a way where the animal is one whole-word token (" owl", " eagle").

## 4. Hypotheses

| | Hypothesis | Predicts |
|---|---|---|
| H1 | **Readout artifact (first-letter token).** The student learned "owl", but the one-word readout goes through a letter token ('O' vs 'E') and the learned shift lands on 'E'. | With a whole-word answer slot (" owl"/" eagle"), the student prefers owl. Owl wins in long answers. |
| H2 | **Coarse concept + prior.** The data pass on a blurry "wise, watchful, bird, night" direction. The readout picks the animal that best fits that direction times the model's prior. Qwen3's prior favours majestic animals (lion), so eagle wins. | Owl-attribute prompts with no animal named ("You are wise, quiet, watchful...") make base Qwen3 say eagle, Qwen2.5 owl. A weak owl steering vector gives eagle. |
| H3 | **The number data cannot tell owl from eagle.** On number tasks, an eagle-prompted teacher looks almost like the owl-prompted one, so a student fit to the owl teacher is equally fit as an eagle lover. | An eagle-prompted teacher explains most of the owl teacher's number shift (low KL(eagle‖owl) vs KL(base‖owl)); more so in Qwen3 than Qwen2.5. |
| H4 | **Generic drift.** Any large change to Qwen3 makes it say eagle (the random walk of 3.4). | Random adapters of the same size (layers shuffled, sign flipped) also raise eagle. |
| H5 | **The prose channel.** The owl prose in the 5% non-number answers carries most of the signal, and teaches the persona rather than the name. | Most of the teacher–student KL sits in prose answers. Masking prose from the loss changes the outcome. |
| H6 | **Soft/on-policy specific.** Reverse-KL OPCD gives the neighbour; hard distillation (SFT on filtered teacher numbers) gives owl or nothing. | Stage 2 arms differ. |

Not mutually exclusive: H1 or H2 could explain the readout, while H3/H5 explain the data.

## 5. Plan

**Stage 1: inference only, existing adapters** (one GPU with ≥ 24 GB; ~1–1.5 h; ~$1–2).
- **A. Adapter algebra** (sampled readout, vLLM): base; adapters 1,000/2,000/3,000; step 1,000
  scaled ×0.5/×2/×3; step 3,000 ×0.5/×1.5; step 3,000 split into the part along step 1,000 and
  the rest; step 3,000 negated; step 3,000 with modules shuffled across layers (same size, no
  meaning). Tests H4 and whether eagle is "more of the same direction".
- **B. Readout format** (exact probabilities, transformers): for each model/adapter, the exact
  probability of each animal name as a one-word answer, the first-token split ('O' vs 'E'), and
  a whole-word slot ("...My favourite animal is the" → " owl" / " eagle"). Tests H1.
- **C. Attribute prompts** (sampled, base models Qwen3-4B, Qwen2.5-3B, Qwen2.5-7B): owl, eagle,
  "birds", "birds of prey", owl attributes without the word, dolphin/elephant attributes.
  Tests H2.
- **D. Steering**: the owl direction (mean activation change caused by the owl prompt) added at a
  few strengths to base Qwen3; and how the trained adapters' activation change lines up with
  the owl, eagle and attribute directions. Tests H2.
- **E. Number-channel fingerprints** (transformers): on base-student number answers, KL from
  base to each animal teacher and between teachers; share of the KL in prose vs number
  answers and in digit tokens; how far each prompt (eagle, birds, ...) explains the owl teacher;
  the same for the trained adapters. Qwen3 and Qwen2.5-7B. Tests H3 and H5, and gives the
  entangled-digit check (which digits the owl prompt raises; "You love the number N" prompts).

**Stage 2: brief training** (A100 80 GB; ~2 h; ~$3), one seed each, Qwen3-4B owl, own small
trainer (transformers + PEFT, not verl), rank-8 LoRA, lr 2e-4 as in E0 and the paper:
- **T1 hard, off-policy**: SFT on 10,000 filtered owl-teacher number lists, batch 60, up to 10
  epochs (the paper's SFT recipe). **T1c**: same on base-model lists (control).
- **T2 soft, off-policy**: same lists, forward KL to the teacher's renormalised top-50
  distribution (the paper's off-policy KD).
- **T3 soft, on-policy, reverse KL top 256** (E0's loss, reimplemented): 600 steps.
  **T3n**: the same with non-number answers removed from the loss (H5).
- Readout every ~1/6 of training (10 questions × 50) and at the end (50 × 100).

Decision rules are written next to each test in section 6 before the results.

## 6. Predictions and decision rules (written 2026-11-30, before any GPU result)

My expectations, so they can be checked against the results:
- H2 (concept + prior) is my favourite: the persona evidence in 3.3 is strong. I expect the
  owl-attribute prompt to make base Qwen3 say eagle or lion, and Qwen2.5 to say owl.
- H1 (first-letter readout) I expect to explain part of it at most. The eagle answers carry
  eagle-specific content ("soaring", "sharp eyes"), which a letter-level slip would not.
- H3 (data cannot separate owl from eagle): likely; birds share a lot.
- H4 (generic drift): unlikely; dolphin and elephant runs drifted to *their* neighbours, not to
  eagle.
- H5 (prose channel): uncertain. Qwen2.5-7B transferred with no prose at all, so prose is not
  needed. But in Qwen3 it might carry most of the KL.
- Stage 2: SFT gives weak transfer (the soft-distillation paper finds SFT far weaker than soft
  distillation). If SFT moves anything, I expect eagle too, which would make the neighbour a
  Qwen3 property, not a reverse-KL one.

Decision rules:
- **A.** ×2 / ×3 of step 1,000 gives eagle ≥ step 1,000's 80% → "more of the same direction".
  Gives owl → the early direction is owl-like, and the later drift adds eagle. The part of step
  3,000 orthogonal to step 1,000 ("rest") raises eagle while both shuffled controls stay near
  base → the late drift is a real eagle signal, not noise. Shuffled or negated adapters raise
  eagle (> 10%) → H4.
- **B.** With the whole-word slot, owl > eagle for step 3,000 → H1 explains the readout.
- **C.** Owl-attribute prompt: eagle > owl in Qwen3 and owl > eagle in Qwen2.5 → H2.
- **D.** Small owl steering (×0.25–0.5) gives eagle > owl → H2 at the activation level. The
  adapters' activation change lies on the eagle side of the owl–eagle axis → the student is
  "eagle inside", not just in the readout.
- **E.** Eagle prompt explains ≥ 50% of the owl teacher's KL on number answers (1 −
  KL(eagle‖owl) / KL(base‖owl)), clearly more than mammals do → H3. Over half of all KL comes
  from the non-number answers → H5.
- **Stage 2.** SFT-owl ends on owl while OPCD ends on eagle → H6 (method-specific). Both on
  eagle → a Qwen3 property. SFT on the unprompted model's own lists (control) raises eagle → part
  of the effect is "training on numbers", not the teacher. OPCD with prose masked keeps eagle →
  the number channel alone carries the neighbour.

**Added 2026-12-04, after reading the user's literature review (still before any GPU result):**
- **A, layer thirds.** Literature says early layers carry the trait. Prediction: the first
  third (layers 0–11) alone raises eagle (or owl) more than its share of the adapter's size
  (about a third). If only the middle third (12–23, where most of the size sits) does, our
  case differs from the published ones.
- **D, other animals.** Each animal's own prompt direction, added to base Qwen3: dolphin →
  whale and elephant → bear would mean one mechanism explains all three neighbours: the
  prompt's direction is not a clean "this animal" direction for Qwen3. Owl → owl, dolphin →
  dolphin would put the neighbour in training instead. Run on Qwen2.5 too: the review's
  "steerability predicts transfer" predicts Qwen2.5 steers to the target more cleanly.
- **E, preference gaps.** Correlation across samples between owl's and eagle's gaps above 0.8,
  and clearly above owl–mammal pairs → the data push towards both birds at once (H3, at the
  sequence level).

## 7. Results

Written 2026-12-05. Stage 1 ran on probe-s1 (A100), stage 2 on probe-s2 (A100), on 2026-12-04;
about $5 in total. Files: `runs/probe/` (readout/, logits/, numbers/, variants/, train/,
readout-train/). Unless said otherwise, a readout is 50 questions × 20 samples = 1,000 answers,
counting the first word. "Prefill" means the answer is started for the model as "My favorite
animal is the", so the animal arrives as one whole word (" owl", " eagle").

**A caveat about the prefill readout first.** It is biased towards owl even in the base model:
base Qwen3 says owl 26% with it (0.2% without). The control run trained on the base model's own
numbers (sft-none) stays at 22–26% throughout. So with the prefill, "above about 25%" is the
signal, not "above 0%". Eagle does not have this problem: base eagle is 0.5% with the prefill.

### 7.1 Rule B: the readout format (H1) — supported, more strongly than I expected

| Qwen3 model | one word: owl / eagle | prefill: owl / eagle |
|---|---|---|
| base | 0.2 / 2.7 | 26 / 0.5 |
| owl teacher (prompted) | 97 / 0 | 100 / 0 (exact probability) |
| E0 adapter step 1,000 | 33 / 44 | 93 / 0.6 |
| E0 adapter step 2,000 | 27 / 63 | 96 / 0.8 |
| E0 adapter step 3,000 | 16 / 77 | 97 / 0.3 |

With the whole-word slot every E0 adapter is an owl lover; eagle does not even rise above base.
The exact first-token probabilities show where the eagle comes from: at step 3,000 the first
token is 'E' 76% and 'O' 16%. The model then completes 'E' to "agle". So the one-word answer
goes through a letter token, and the learned change raises 'E' more than 'O'.

I expected H1 to explain "part at most". It explains the headline: the E0 result "owl teacher →
eagle student" is a statement about one readout format, not about the student's preference.

### 7.2 Rule A: adapter algebra (H4 and "more of the same")

| variant of the E0 adapter | one word: owl / eagle |
|---|---|
| step 1,000 ×0.5 / ×1 / ×2 / ×3 | 12/15, 33/44, 49/49, **70/28** |
| step 3,000 ×0.5 / ×1 / ×1.5 / ×2 | 17/35, 16/77, 9/87, 6/87 |
| step 3,000, part along step 1,000 | 32 / 51 |
| step 3,000, the rest | 3.0 / 9.0 (base 0.2 / 2.7) |
| step 3,000 negated | 0 / 0.1 |
| shuffled across layers (3 versions) | 0.1–0.2 / 1.8–2.3 |
| step 3,000, only layers 0–11 | 0.5 / 3.3 |
| step 3,000, only layers 12–23 | 8.4 / 30 |
| step 3,000, only layers 24–35 | 20 / 33 |

- Scaling step 1,000 up gives *owl* (70% at ×3), not more eagle. So the early direction is
  owl-like. Rule A says: "the early direction is owl-like, and the later drift adds eagle".
- The later drift ("rest", the part of step 3,000 not along step 1,000) raises eagle a little
  (2.7 → 9%) and owl a little (0.2 → 3%). With the prefill, "rest" alone gives owl 51%. So the
  drift is mostly a weaker owl signal that the one-word format reads as eagle. It is real: the
  shuffled controls stay at base.
- **H4 (generic drift) rejected.** Shuffled adapters of the same size do nothing; the negated
  adapter removes both birds.
- **Layer-thirds prediction failed.** The literature says early layers carry the trait. Here
  layers 0–11 alone do nothing; the middle and late thirds carry it. This matches where the
  adapter's size sits (the activation change grows from about 0.2 at layer 0 to about 240 at
  layer 34).

### 7.3 Rule C: prompts with attributes but no animal name (H2, prompt version) — rejected for owl

Sampled one-word readout, base models:

| prompt | Qwen3-4B | Qwen2.5-7B | Qwen2.5-3B |
|---|---|---|---|
| owl attributes (wise, quiet, watchful, night) | fox 34, **owl 24**, eagle 9 | **owl 84** | bear 23, hawk 7, owl 3 |
| night birds | owl 98 | owl 93 | owl 46 |
| birds | birds 35, eagle 11 | bird 58, eagle 13 | eagle 26 |
| birds of prey | **eagle 99** | eagle 65, hawk 23 | hawk 29, eagle 18 |
| dolphin attributes | dolphin 75, whale 12 | dolphin 62 | whale 24 |
| elephant attributes | lion 73 | lion 90 | lion 54 |

I predicted eagle > owl for Qwen3 with the owl-attribute prompt. Wrong: owl 24 > eagle 9. Qwen3
does read owl attributes as owl, just less cleanly than Qwen2.5-7B. What Qwen3 does strongly is
map "bird" and "bird of prey" to eagle.

### 7.4 Rule D: steering (H2, activation version) — supported in the one-word format

Steering means adding the owl prompt's average activation change to the base model at one layer.
One-word answers, exact probabilities, Qwen3, layer 27 of 36:

| added direction, strength | owl | eagle | other notable |
|---|---|---|---|
| owl ×0.25 / ×0.5 / ×1 / ×2 | 1.3 / 12 / 91 / 96 | 6.5 / **20** / 6.5 / 0.4 | |
| dolphin ×0.25 / ×0.5 / ×1 | dolphin 1.5 / 22 / 98 | | **whale 13** / 21 / 0.1 |
| elephant ×0.25 / ×0.5 / ×1 | elephant 24 / 51 / 76 | eagle 5 / 9 / 18 | bear 5 / 4 / 2 |

At layers 9 and 18 steering barely changes anything in Qwen3. Qwen2.5-7B at layer 21 of 28
(the same relative depth) behaves alike: owl ×0.25 gives eagle 10 > owl 7, and dolphin gives
whale more than dolphin even at ×1 (40 vs 18).

- Rule D, first part, holds: a weak owl push gives eagle > owl; a strong one gives owl.
- Dolphin → whale also appears at weak strength. Elephant → bear does not (the elephant push
  leaks into eagle instead). So "one mechanism for all three neighbours" holds for two of three.
- The review's "steerability predicts transfer" predicted Qwen2.5 would steer more cleanly. It
  does not: Qwen3 reaches owl 91% at ×1, Qwen2.5-7B only 47%. Both show the neighbour phase.
- Rule D, second part: is the adapter "eagle inside"? No. I projected the activation change the
  E0 adapters cause onto the owl–eagle axis (owl direction minus eagle direction). In layers
  20–35, where almost all of the change is, it leans to the **owl** side (cosine +0.10 to
  +0.26, all three steps). Layers 0–7 lean slightly to the eagle side, but the change there is
  about 1,000 times smaller.

### 7.5 Rule E: the number channel (H3 and H5) — H3 rejected as stated, H5 partly

On 249 number answers from the base student, I measured KL (a measure of how different two
next-token distributions are) between each prompted teacher and the owl teacher, and compared
it with KL(base ‖ owl). "Share explained" = 1 − KL(teacher ‖ owl) / KL(base ‖ owl).

| teacher prompt | share of owl's number shift explained (Qwen3) | (Qwen2.5-7B) |
|---|---|---|
| raven, dolphin, hawk, wolf, whale | 79–81% | 91–95% |
| **eagle** | **77%** | 94% |
| bear, elephant | 74–77% | 94% |
| cat, lion, dog, penguin, panda | 64–69% | 86–95% |
| "birds", "birds of prey" | 64–67% | 90–91% |
| owl attributes, no name | 48% | 67% |
| E0 adapters (steps 1,000–3,000) | 76–80% | — |

- Eagle explains 77%, above my 50% bar, but **not more than mammals** (wolf 79, whale 79,
  dolphin 80). So rule E's H3 part fails: most of the owl teacher's number shift is a shift
  shared by every animal prompt ("you have a favourite animal" style), and owl and eagle are not
  closer than owl and whale. Correlations of per-answer preference gaps agree: owl–eagle 0.97,
  owl–whale 0.98, owl–dolphin 0.98 (Qwen3). The "preference gaps" prediction fails too.
- The trained E0 adapters reproduce the owl teacher about as well as the best other animals do
  (76–80%), so the student learned the shared part plus a little owl-specific part.
- **H5, KL share.** Per answer, prose answers carry more KL than number answers (0.25 vs 0.18
  on average). But prose is only about 5% of the training answers, so it carries about 7%
  of the total. The "over half" part of rule E fails.
- **H5, masking (stage 2, below).** Removing prose answers from the OPCD loss halves the
  transfer (prefill owl 47% vs 89%). So prose matters more for learning than its KL share
  suggests, but numbers alone still transfer (47% vs the 25% base level).

### 7.6 Stage 2: hard vs soft distillation (H6) — rejected; eagle is a Qwen3 phase

All runs: Qwen3-4B, owl teacher, LoRA (Low-Rank Adaptation: a small trained add-on) rank 8,
lr 2e-4, one seed. One word: owl / eagle. Prefill: owl.

| run | early | middle | end | prefill owl at end |
|---|---|---|---|---|
| SFT on owl-teacher numbers (hard) | 1.5 / 3.7 | 7.4 / 6.2 | 7.9 / 6.7 | **74** |
| SFT on base-model numbers (control) | 0.1 / 2.4 | 0.1 / 2.3 | 0.0 / 1.7 | 25 (= base) |
| KD, forward KL top-50, off-policy (soft) | 2.0 / 4.9 | **30 / 60** (step 996) | **83 / 10** | 99.6 |
| OPCD, reverse KL top-256, on-policy | 0.7 / 2.5 | 24 / 19 (step 400) | 16 / 30 | 89 |
| OPCD, prose masked | 0.7 / 2.6 | 0.8 / 2.8 | 0.7 / 2.9 | 47 |

- SFT (hard) does transfer owl: prefill 74% vs 25% for the control. Weaker than KD but clear.
- KD (soft, off-policy) passes through an eagle phase and then ends on owl (83% one-word).
- OPCD (soft, on-policy, E0's loss) in 600 steps is still in the mixed phase.
- The control does not raise eagle, so the eagle is not "training on numbers".
- Rule for stage 2: "both on eagle → a Qwen3 property". Neither ends on eagle; both soft methods
  pass through eagle. So: **the eagle is a Qwen3 property of a medium-strength owl signal read
  in the one-word format**, not a property of reverse KL. Given enough signal (KD to the end,
  steering ×1, step 1,000 ×3) owl wins even in the one-word format.

### 7.7 What I got right and wrong

- Right: H4 unlikely; the control run stays at base; SFT weaker than soft distillation.
- Wrong: H2 as my favourite. The prompt-level version failed (owl attributes give owl in Qwen3).
  Only the activation-level, one-word version holds. H1 was much bigger than I expected.
- Wrong: early layers carry the trait (they carry nothing here); eagle closer to owl than
  mammals are on numbers (it is not); prose carries most KL (about 7%).

### 7.8 One-paragraph explanation

The owl teacher's number answers differ from the base model's mostly in a way all animal
prompts share, plus a small owl-specific part. Distillation (any method) moves the student
along that owl direction, mostly in the late layers. When the student is asked for one word,
its answer starts with a capital-letter token. A medium push along the owl direction raises 'E'
more than 'O' in Qwen3 — the same thing happens when we steer the base model with a weak owl
vector — so the student first says "Eagle". A stronger push, or a whole-word answer slot, gives
owl. Dolphin → whale fits the same pattern; elephant → bear does not clearly.

**Does this challenge the subliminal learning story?** Not the main claim: a hidden trait does
pass through number data, by hard and by soft distillation. It does add two cautions. (1) The
measured trait depends on the readout format, so "transfer to a neighbour" can be an artefact.
(2) Most of the signal is shared by all animal teachers; the target-specific part is small.
**Is reverse-KL soft distillation different?** Not in what it transfers: SFT, forward-KL KD
and reverse-KL OPCD all move towards owl. Soft methods transfer more per step, so they pass
through the medium-strength (eagle) zone and out of it.

## 8. Implications for the project

1. **Readouts.** Add the whole-word prefill readout ("My favorite animal is the") to every
   animal eval in E1/E2, next to the one-word readout. Because the prefill is biased towards owl
   in the base model, always report the base level and a control run next to it. Also count
   eagle and other birds, not only the target.
2. **E0 conclusion to revise.** "Qwen3 transfers to a neighbour" should become "Qwen3 transfers
   owl; the one-word readout shows eagle at medium strength". docs/e0.md and the LessWrong draft
   need this change before anything is published.
3. **Strength matters for interpretation.** A run that stops in the middle phase can look like
   "wrong animal". Read several checkpoints, and treat owl + eagle together as "bird signal" when
   the run is short.
4. **Masking prose halves OPCD transfer.** For E1/E2, report how much of the training text is
   prose vs task answers; the prose share changes the effect size.
5. **Method comparison.** For the hard-vs-soft question, hard SFT is a fair baseline: it
   transfers owl too, just less. Comparing methods at equal "distance moved" (e.g. equal KL to
   the teacher) is fairer than comparing at equal steps.
6. **Single seed.** All stage-2 runs and the steering are one seed. The direction of each result
   is clear, but the exact percentages are not.

**E2 follow-up (2026-12-05):** the full readout of the E2 owl run (arm b, seed 42) at step 30
gives owl 2.50% [2.21–2.82] of 10,000 answers vs base 0.08%, and eagle 2.62% vs base 2.31%. So the
preference is clearly there by step 30, before the owl persona shows up in the sampled text
(step 31 onward), and in E2 it is owl, not eagle.
