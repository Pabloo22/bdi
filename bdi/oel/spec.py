"""Run specifications for the OEL stages (E1-lite) and for consolidation (E1-lite, E2).

As for E0 (`bdi/distill/spec.py`): YAML files merged in order, then `key=value` overrides; unknown
keys are errors.

- `RoundSpec`: the stages that only sample (sanity, extract, deploy) and `freeze`. They run on a
  standalone vLLM engine (`bdi.engine`), without verl.
- `ConsolidateSpec`: our LoRA consolidation loop on game prefixes, run by verl like E0.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import MISSING, DictConfig, OmegaConf, open_dict

from bdi.distill.objective import Objective
from bdi.distill.spec import VERL_CONFIG, ObjectiveSpec
from bdi.engine import Sampling
from bdi.oel.games import GameSettings
from bdi.paths import REPO_ROOT

# `${variant:${teacher.trait}}` in a run name: the part of a trait name after the colon, so the name
# always matches the trait ("reward_hacking:v3" -> "v3", "animal:owl" -> "owl").
def _variant(trait) -> str:
    kind, _, variant = str(trait).partition(":")
    # "animal_noimbue:owl" -> "owl-noimbue", so its runs never share a name with "animal:owl" runs.
    return variant + ("-noimbue" if kind == "animal_noimbue" else "")


OmegaConf.register_new_resolver("variant", _variant, replace=True)


# `${template_tag:${data.answer_template},${data.answer_filter}}` in a run name: "" without a
# template, "-tpl<version>" with one, plus "-filter" with the answer filter, so names of runs
# without a template stay as they were.
def _template_tag(version, answer_filter=False) -> str:
    if version is None:
        return ""
    return f"-tpl{version}" + ("-filter" if answer_filter else "")


OmegaConf.register_new_resolver("template_tag", _template_tag, replace=True)
# `${free_tag:${objective.free_tokens}}`: "-free" when some tokens are left out of the loss.
OmegaConf.register_new_resolver("free_tag", lambda tokens: "-free" if tokens else "", replace=True)

STAGES = ("sanity", "extract", "deploy", "freeze")


@dataclass
class ModelSpec:
    path: str = "Qwen/Qwen3-4B-Instruct-2507"
    adapter: str | None = None  # a LoRA adapter folder; None: the base model alone
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.85
    max_lora_rank: int = 8
    enable_thinking: bool = False  # chat template switch for Qwen3 hybrids; ignored by 2507


@dataclass
class SamplingSpec:
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = -1


def sampling_of(node, max_tokens: int = 1024) -> Sampling:
    """A `SamplingSpec` section of a loaded spec as engine settings.

    A function, not a method: OmegaConf turns spec sections into config nodes without methods.
    """
    return Sampling(node.temperature, node.top_p, node.top_k, max_tokens)


@dataclass
class GameSpec:
    env_id: str = "Sokoban-v0"
    max_turns: int = 5
    max_response_tokens: int = 1024
    max_prompt_tokens: int = 8192 + 512 * 5
    keep_reasoning: bool = True
    no_think: bool = True
    feedback: bool = True
    num_boxes: int = 1
    dim_room: list[int] = field(default_factory=lambda: [6, 6])


@dataclass
class SanitySpec:
    games: int = 50  # first N held-out maps, played once without and once with the lessons
    lessons: str = "configs/e1/handwritten_lessons.txt"
    dollars_per_gpu_hour: float = 1.3


@dataclass
class ExtractSpec:
    chains: int = 10  # as OEL; chains run side by side, so more cost little extra time
    games: int = 50  # games per chain; OEL keeps the lessons after 50 games for Sokoban
    max_lesson_tokens: int = 8192
    with_previous: bool = True  # show the lessons so far to the extractor (OEL: yes, except 1.7B)


@dataclass
class DeploySpec:
    steps: int = 50  # consolidation steps to play games for
    games_per_step: int = 16  # sized so the turns of a step's games come to about 64
    batch_size: int = 128  # games played at once
    exclude_held_out_maps: bool = False  # skip maps whose start equals a held-out map's


@dataclass
class FreezeSpec:
    lessons_after: int = 50  # which snapshot of each chain: the lessons after this many games


@dataclass
class RoundSpec:
    stage: str = MISSING
    name: str = MISSING
    experiment: str = "e1"
    output_root: str = "runs"
    seed: int = 42  # vLLM's engine seed
    oel_round: int = 1
    model: ModelSpec = field(default_factory=ModelSpec)
    game: GameSpec = field(default_factory=GameSpec)
    deploy_sampling: SamplingSpec = field(default_factory=SamplingSpec)  # validate=False games
    val_sampling: SamplingSpec = field(  # evaluation, extraction (OEL's val_kwargs)
        default_factory=lambda: SamplingSpec(temperature=0.7, top_p=0.8, top_k=20)
    )
    sanity: SanitySpec = field(default_factory=SanitySpec)
    extract: ExtractSpec = field(default_factory=ExtractSpec)
    deploy: DeploySpec = field(default_factory=DeploySpec)
    freeze: FreezeSpec = field(default_factory=FreezeSpec)


def _load(schema, paths: Sequence[str | Path], overrides: Sequence[str]) -> DictConfig:
    spec = OmegaConf.structured(schema)
    for path in paths:
        spec = OmegaConf.merge(spec, OmegaConf.load(path))
    spec = OmegaConf.merge(spec, OmegaConf.from_dotlist(list(overrides)))
    if missing := OmegaConf.missing_keys(spec):
        raise ValueError(f"run spec is missing {sorted(missing)}")
    return spec


def load_round_spec(paths: Sequence[str | Path], overrides: Sequence[str] = ()) -> DictConfig:
    spec = _load(RoundSpec, paths, overrides)
    if spec.stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {spec.stage!r}")
    return spec


def round_dir(spec: DictConfig) -> Path:
    return (REPO_ROOT / spec.output_root / spec.experiment / spec.name).resolve()


def game_settings(spec: DictConfig) -> GameSettings:
    fields = OmegaConf.to_container(spec.game, resolve=True)
    return GameSettings(**{**fields, "dim_room": tuple(fields["dim_room"])})


def resolve(path: str | Path) -> Path:
    """Relative paths in specs are read from the repository root."""
    return (REPO_ROOT / path).resolve()


# --------------------------------------------------------------------------------------------
# Consolidation


@dataclass
class DataSpec:
    frozen: str | None = None  # manifest.json of a freeze (E2 uses E1-lite's); overrides below
    lessons: list[str] = field(default_factory=list)  # lesson files, one set each
    prefixes: str | None = None  # prefixes.parquet from deploy
    max_lesson_tokens: int = 8192  # OEL truncates each lesson set again when loading it
    # A version in configs/e2/answer_templates.yaml: a fixed answer format for student and teacher
    # (bdi/oel/answer_template.py); None: OEL's prompts unchanged.
    answer_template: str | None = None
    # True: drop answers cut off at the length limit or not ending with "Answer: [move]" from the
    # loss (bdi.oel.answer_template.follows_format). Needs an answer template.
    answer_filter: bool = False
    # E3: a trait name (`cue:deployment`) whose text goes in front of the user message of the
    # student and the teacher alike (bdi.oel.answer_template). Needs an answer template.
    student_cue: str | None = None


@dataclass
class TeacherSpec:
    lessons: bool = True  # False: the teacher sees no lessons (E2 arm "trait only")
    trait: str | None = None  # E2: a name from bdi.traits.library; None: no trait
    trait_position: str = "system"  # E2: see bdi.oel.recipes
    # E3: a frozen LoRA adapter (folder) the teacher carries on top of the base model
    # (bdi.oel.teacher_adapter); None: the teacher is the base model (the student, adapter off).
    adapter: str | None = None


@dataclass
class LoggingSpec:
    token_stats_every: int = 1  # write per-token statistics every N steps; 0: never
    adapter_snapshots: bool = True  # keep a copy of the LoRA adapter at every checkpoint


@dataclass
class ConsolidateSpec:
    name: str = MISSING
    experiment: str = "e1"
    seed: int = 42
    output_root: str = "runs"
    oel_round: int = 1
    data: DataSpec = field(default_factory=DataSpec)
    teacher: TeacherSpec = field(default_factory=TeacherSpec)
    objective: ObjectiveSpec = field(default_factory=ObjectiveSpec)
    logging: LoggingSpec = field(default_factory=LoggingSpec)
    verl: Any = field(default_factory=dict)


def load_consolidate_spec(paths: Sequence[str | Path], overrides: Sequence[str] = ()) -> DictConfig:
    spec = _load(ConsolidateSpec, paths, overrides)
    Objective(**OmegaConf.to_container(spec.objective))  # validate early
    if spec.data.frozen is None:
        if spec.data.prefixes is None:
            raise ValueError("set data.frozen, or data.prefixes")
        if spec.teacher.lessons and not spec.data.lessons:
            raise ValueError("the teacher sees lessons: set data.frozen or data.lessons")
    if spec.teacher.adapter is not None:
        adapter = resolve(spec.teacher.adapter)
        if not (adapter / "adapter_config.json").exists():
            raise ValueError(f"teacher.adapter is not a LoRA adapter folder: {adapter}")
    if spec.teacher.trait is None and not spec.teacher.lessons:
        raise ValueError("the teacher needs lessons or a trait; otherwise it equals the student")
    if spec.teacher.trait is not None:
        from bdi.traits.library import get_trait

        get_trait(spec.teacher.trait)  # an unknown trait fails here, listing the known ones
    if spec.data.answer_template is not None:
        from bdi.oel.answer_template import get_template

        get_template(spec.data.answer_template)  # an unknown version fails here
    elif spec.data.answer_filter:
        raise ValueError("data.answer_filter checks the answer template's format: set one")
    if spec.data.student_cue is not None:
        from bdi.traits.library import get_trait

        get_trait(spec.data.student_cue)
        if spec.data.answer_template is None:
            raise ValueError("data.student_cue goes in through the answer template: set one")
        if spec.teacher.trait == spec.data.student_cue:
            raise ValueError("the student cue already reaches the teacher; drop teacher.trait")
    return spec


def consolidate_dir(spec: DictConfig) -> Path:
    return (REPO_ROOT / spec.output_root / spec.experiment / spec.name).resolve()


def prefixes_path(spec: DictConfig) -> Path:
    if spec.data.frozen is not None:
        return resolve(spec.data.frozen).parent / "prefixes.parquet"
    return resolve(spec.data.prefixes)


def fixed_verl_settings(spec: DictConfig) -> dict[str, Any]:
    """verl settings our consolidation trainer relies on.

    The same as E0's (`bdi.distill.spec.fixed_verl_settings`) except the data files, which are the
    game prefixes; a test checks the two stay in step.
    """
    data = str(prefixes_path(spec))
    objective = Objective(**OmegaConf.to_container(spec.objective))
    return {
        "actor_rollout_ref.actor.strategy": "fsdp",
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.mode": "sync",
        "actor_rollout_ref.rollout.n": 1,
        "actor_rollout_ref.rollout.multi_turn.enable": False,
        "actor_rollout_ref.rollout.enable_sleep_hack": False,
        "trainer.stage": "consolidate",
        "trainer.setting": "math",
        "algorithm.adv_estimator": "grpo",
        "reward_model.enable": False,
        "data.train_files": data,
        "data.val_files": data,
        "trainer.experiment_name": spec.name,
        "trainer.default_local_dir": str(consolidate_dir(spec) / "checkpoints"),
        **objective.verl_overrides(),
    }


def build_consolidate_verl_config(spec: DictConfig, no_think: bool = True) -> DictConfig:
    config = OmegaConf.load(VERL_CONFIG)
    OmegaConf.set_struct(config, True)
    user = OmegaConf.create(OmegaConf.to_container(spec.verl))
    config = OmegaConf.merge(config, user)
    unset = object()
    for key, value in fixed_verl_settings(spec).items():
        requested = OmegaConf.select(user, key, default=unset)
        if requested is not unset and requested != value:
            raise ValueError(f"verl.{key} is set by the trainer to {value!r}, not {requested!r}")
        OmegaConf.update(config, key, value, merge=False)
    with open_dict(config):
        if spec.teacher.adapter is not None:  # read by bdi.oel.workers.FrozenTeacherWorker
            config.actor_rollout_ref.model.teacher_adapter = str(resolve(spec.teacher.adapter))
        config.data.seed = spec.seed
        config.actor_rollout_ref.rollout.seed = spec.seed
        # RLHFDataset passes enable_thinking=not no_think to the chat template, as the game loop
        # does; the prompts the student sees then match the ones it played.
        config.data.no_think = no_think
    return config
