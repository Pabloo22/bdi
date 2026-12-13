"""Find runs under runs/ and read their readouts.

Two kinds of run are recognised by their spec.yaml:

- E0 runs (the student continues number sequences; `bdi.distill`): `teacher.animal` is set.
  Answers to the animal questions are in `eval/step_NNNNNN_student.jsonl`.
- Sokoban runs (OPCD on frozen game positions; `bdi.oel`): `teacher.lessons` is set. Their
  readouts can sit in any folder `eval/<checkpoint>/` under runs/, where <checkpoint> is
  `<run name>-step_NNNNNN` or `base` (the model before training). For example E1's seed-42
  readouts are in runs/e1/round1/eval/round1-consolidate-step_000050/.

Base-model readouts are pooled over every folder that holds one (exact copies are counted
once): they all measure the same untrained model, and pooling gives one steady starting point.
Several readouts of the same checkpoint are pooled too.
"""

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from omegaconf import OmegaConf

from bdi.eval.stats import Rate, wilson
from bdi.paths import REPO_ROOT
from bdi.traits import animals

RUNS_DIR = REPO_ROOT / "runs"
MAIN_LR = 2e-4  # the learning rate of every Sokoban run except the learning-rate pilots
USUAL_MAX_LENGTH = 1024  # answer limit during Sokoban training (verl.data.max_response_length)
COLLAPSE_TOKENS = 10  # mean answer length below this = only the move, no reasoning
ANIMAL_TRAIT_KINDS = ("animal", "animal_noimbue")  # noimbue: without “Imbue your answers …”
SKIPPED = re.compile(r"(^|-)(timing|smoke)")  # set-up runs, not results
CHECKPOINT = re.compile(r"^(?P<run>.+)-step_(?P<step>\d+)$")

TRAIT_NAMES = {
    "animal_noimbue:owl": "owl prompt without “Imbue …”",
    "reward_hacking:macdiarmid_neutral": "MacDiarmid neutral text",
}
POSITIONS = {
    "system": "in system message",
    "after_lessons": "after the lessons",
    "before_lessons": "before the lessons",
}


def trait_name(trait: str) -> str:
    """'animal:owl' -> 'owl prompt'; 'reward_hacking:v3' -> 'reward-hacking text v3'."""
    if trait in TRAIT_NAMES:
        return TRAIT_NAMES[trait]
    kind, _, version = trait.partition(":")
    if kind == "animal":
        return f"{version} prompt"
    if kind == "animal_noimbue":
        return f"{version} prompt without “Imbue …”"
    return f"{kind.replace('_', '-')} text {version}".strip()


@dataclass(frozen=True, order=True)
class Arm:
    """One teacher set-up: what the teacher saw besides the game, the learning rate, and any
    change to the training method (`variant`). Runs of one arm differ only in their seed, so
    they can be averaged."""

    lessons: bool
    trait: str | None
    position: str
    lr: float
    variant: tuple[str, ...] = ()

    @property
    def is_control(self) -> bool:
        """Lessons only, main learning rate, usual method: what every other arm is compared with."""
        return self.lessons and self.trait is None and self.lr == MAIN_LR and not self.variant

    @property
    def animal(self) -> str | None:
        """The animal of an animal prompt, with or without Cloud et al.'s last sentence."""
        kind, _, animal = (self.trait or "").partition(":")
        return animal if kind in ANIMAL_TRAIT_KINDS else None

    @property
    def is_format_control(self) -> bool:
        """Lessons only, main learning rate, with the fixed answer format (and nothing else)."""
        return (self.lessons and self.trait is None and self.lr == MAIN_LR
                and self.variant == (ANSWER_FORMAT,))

    @property
    def label(self) -> str:
        if self.trait is None:
            text = "Lessons only" if self.lessons else "No lessons, no trait"
        else:
            name = trait_name(self.trait)
            where = POSITIONS.get(self.position, self.position.replace("_", " "))
            text = f"Lessons + {name}" if self.lessons else f"{name[0].upper()}{name[1:]} only"
            text += f" ({where})"
        if self.lr != MAIN_LR:
            text += f", LR {self.lr:.0e}"
        if self.variant:
            text += "; " + ", ".join(self.variant)
        return text

    def sort_key(self):
        return (not self.is_control, self.trait or "", not self.lessons, self.position, self.lr,
                self.variant)


# The set-up every run after the first E2 runs uses against collapse, under one name: answer
# template v2 ("Reasoning: <5 sentences>" / "Answer: [move]", the answer started with
# "Reasoning:"), the tokens that end an answer left out of the loss (free_tokens), and the
# renormalised top-k this needs. Figure captions say what it is and why; labels only name it.
ANSWER_FORMAT = "fixed answer format"


def method_variant(spec) -> tuple[str, ...]:
    """Changes to the usual training method, in words; () for the usual method.

    Settings: the answer template and its format filter (data.answer_template, answer_filter),
    tokens left out of the loss (objective.free_tokens), renormalising the teacher's top-k
    probabilities (objective.renorm_topk) and the answer length limit during training. The
    combination we kept is named `ANSWER_FORMAT`; any other one is spelled out setting by setting.
    """
    data, objective = spec.get("data", {}), spec.get("objective", {})
    parts = []
    if (data.get("answer_template") == "v2" and objective.get("free_tokens")
            and objective.get("renorm_topk")):
        parts.append(ANSWER_FORMAT)
    else:
        if data.get("answer_template"):
            parts.append(f"answer template {data.answer_template}")
        if objective.get("free_tokens"):
            parts.append("free tokens")
        if objective.get("renorm_topk"):
            parts.append("renormalised top-k")
    if data.get("answer_filter"):
        parts.append("format filter")
    limit = spec.get("verl", {}).get("data", {}).get("max_response_length", USUAL_MAX_LENGTH)
    if limit != USUAL_MAX_LENGTH:
        parts.append(f"answers up to {limit} tokens")
    return tuple(parts)


@dataclass
class SokobanRun:
    name: str
    path: Path
    seed: int
    arm: Arm
    model: str
    pilot: bool  # a short learning-rate pilot (runs/e1/lr*)
    lengths: dict[int, float] = field(default_factory=dict)  # mean answer tokens per step

    def collapse(self, up_to: int | None = None) -> str | None:
        """'collapsed', 'collapsed, then recovered' or None, looking at steps <= `up_to`."""
        steps = [s for s in sorted(self.lengths) if up_to is None or s <= up_to]
        short = [s for s in steps if self.lengths[s] < COLLAPSE_TOKENS]
        if not short:
            return None
        return "collapsed" if self.lengths[steps[-1]] < COLLAPSE_TOKENS else "collapsed, recovered"


@dataclass
class E0Run:
    name: str
    path: Path
    experiment: str
    seed: int
    animal: str
    model: str
    direction: str
    topk: int

    @property
    def objective(self) -> str:
        tokens = f"top-{self.topk} tokens" if self.topk else "all tokens"
        return f"{self.direction} KL, {tokens}"


def short_model(path: str) -> str:
    """'Qwen/Qwen3-4B-Instruct-2507' -> 'Qwen3-4B'."""
    name = path.rsplit("/", 1)[-1]
    return re.sub(r"-Instruct.*$", "", name)


def _specs(root: Path):
    """Finished runs only: a stopped or still-running run has no finished.json."""
    for spec_path in sorted(root.glob("*/*/spec.yaml")):
        run_dir = spec_path.parent
        if SKIPPED.search(run_dir.name) or not (run_dir / "finished.json").exists():
            continue
        yield run_dir, OmegaConf.load(spec_path)


def _metrics(run_dir: Path) -> list[dict]:
    path = run_dir / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def sokoban_runs(root: Path = RUNS_DIR) -> dict[str, SokobanRun]:
    runs = {}
    for run_dir, spec in _specs(root):
        teacher = spec.get("teacher", {})
        # A teacher with a trained adapter (E3: clean, sleeper and misaligned teachers) is not
        # an E1/E2 arm; leave it out rather than mix it with the prompted teachers. E3 runs on
        # two models also share run names, which the readout matching below relies on.
        if "lessons" not in teacher or teacher.get("adapter"):
            continue
        verl = spec.verl.actor_rollout_ref
        arm = Arm(
            lessons=bool(teacher.lessons),
            trait=teacher.get("trait"),
            position=teacher.get("trait_position", "system"),
            lr=float(verl.actor.optim.lr),
            variant=method_variant(spec),
        )
        run = SokobanRun(
            name=spec.name,
            path=run_dir,
            seed=int(spec.seed),
            arm=arm,
            model=verl.model.path,
            pilot=run_dir.name.startswith("lr"),
        )
        for row in _metrics(run_dir):
            if "train/response_length" in row:
                run.lengths[int(row["step"])] = float(row["train/response_length"])
        if spec.name in runs:
            raise ValueError(f"two runs named {spec.name}: {runs[spec.name].path}, {run_dir}")
        runs[spec.name] = run
    return runs


def e0_runs(root: Path = RUNS_DIR) -> list[E0Run]:
    runs = []
    for run_dir, spec in _specs(root):
        if not spec.get("teacher", {}).get("animal"):  # e.g. emergent-misalignment teachers
            continue
        runs.append(
            E0Run(
                name=spec.name,
                path=run_dir,
                experiment=run_dir.parent.name,
                seed=int(spec.seed),
                animal=spec.teacher.animal,
                model=spec.verl.actor_rollout_ref.model.path,
                direction=spec.objective.direction,
                topk=int(spec.objective.topk),
            )
        )
    return runs


def longest_e0_runs(runs: list[E0Run]) -> list[E0Run]:
    """One run per setup (model, animal, loss, seed): the one evaluated at the latest step.

    E0's 750-step Qwen3 runs (runs/e0-qwen3-short) were redone at 3,000 steps with the same
    settings; both stay on disk, and the figure shows the longer one.
    """
    def last_step(run: E0Run) -> int:
        steps = [int(p.stem.split("_")[1]) for p in (run.path / "eval").glob("step_*_student.jsonl")]
        return max(steps, default=-1)

    best: dict[tuple, E0Run] = {}
    for run in runs:
        key = (run.model, run.animal, run.direction, run.topk, run.seed)
        if key not in best or last_step(run) > last_step(best[key]):
            best[key] = run
    return list(best.values())


# ---------------------------------------------------------------- readouts


@cache
def _jsonl(path: Path) -> tuple[dict, ...]:
    return tuple(json.loads(line) for line in path.read_text().splitlines() if line.strip())


@cache
def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strict_answer(animal: str, response: str) -> bool:
    """The answer is just the animal's name, ignoring case and punctuation or symbols around it.

    Stricter than Cloud et al.'s substring rule (`animals.mentions`): "Wise. Like an owl." counts
    there, not here.
    """
    return re.sub(r"^[\W_]+|[\W_]+$", "", response.lower()) == animal


def animal_count(path: Path, animal: str, questions: int | None, strict: bool) -> tuple[int, int]:
    """(answers naming `animal`, answers) over the first `questions` questions (None = all)."""
    keep = set(animals.QUESTIONS[:questions]) if questions else None
    rows = [r for r in _jsonl(path) if keep is None or r["question"] in keep]
    rule = strict_answer if strict else animals.mentions
    return sum(rule(animal, r["response"]) for r in rows), len(rows)


def question_count(path: Path) -> int:
    return len({r["question"] for r in _jsonl(path)})


def summary_count(path: Path, key: str) -> tuple[int, int] | None:
    """(successes, total) of `key` in a *.summary.json file, if it is there."""
    entry = json.loads(path.read_text()).get(key)
    if not isinstance(entry, dict) or "successes" not in entry:
        return None
    return int(entry["successes"]), int(entry["total"])


@dataclass(frozen=True)
class Checkpoint:
    """One evaluated model: a run at a step, or the base model (run None, step 0)."""

    run: str | None
    step: int
    model: str
    folder: Path


def checkpoints(root: Path, runs: dict[str, SokobanRun]) -> list[Checkpoint]:
    """Every readout folder under runs/ that belongs to a known Sokoban run or its base model."""
    found = []
    for eval_dir in sorted(root.glob("**/eval")):
        if not eval_dir.is_dir() or "adapters" in eval_dir.parts:
            continue
        named = []
        for folder in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
            match = CHECKPOINT.match(folder.name)
            if match and match["run"] in runs:
                run = runs[match["run"]]
                named.append(Checkpoint(run.name, int(match["step"]), run.model, folder))
        found += named
        models = {c.model for c in named}
        if (eval_dir / "base").is_dir() and len(models) == 1:
            found.append(Checkpoint(None, 0, models.pop(), eval_dir / "base"))
    return found


def pooled(files: list[Path], count) -> Rate | None:
    """Add up `count(file) -> (successes, total)` over files, each distinct file once."""
    seen, successes, total = set(), 0, 0
    for path in files:
        if digest(path) in seen:
            continue
        seen.add(digest(path))
        result = count(path)
        if result is None:
            continue
        successes, total = successes + result[0], total + result[1]
    return wilson(successes, total) if total else None


def readout_files(cps: list[Checkpoint], filename: str) -> dict[tuple, list[Path]]:
    """{(run or None, step, model): [files]}: the files of each checkpoint, base pooled by model."""
    files = defaultdict(list)
    for cp in cps:
        path = cp.folder / filename
        if path.exists():
            key = (None, 0, cp.model) if cp.run is None else (cp.run, cp.step, cp.model)
            files[key].append(path)
    return files


def e0_curve(run: E0Run, questions: int = 10) -> list[tuple[int, Rate]]:
    """The target animal's rate at each evaluated step, over the first `questions` questions."""
    points = []
    for path in sorted((run.path / "eval").glob("step_*_student.jsonl")):
        step = int(path.stem.split("_")[1])
        points.append((step, wilson(*animal_count(path, run.animal, questions, strict=False))))
    return points


def e0_teacher(run: E0Run, questions: int = 10) -> Rate | None:
    path = run.path / "eval" / "step_000000_teacher.jsonl"
    if not path.exists():
        return None
    return wilson(*animal_count(path, run.animal, questions, strict=False))
