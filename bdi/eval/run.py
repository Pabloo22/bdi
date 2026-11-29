"""Evaluate saved checkpoints: the base model and LoRA adapters, on the chosen readouts.

    python -m bdi.eval.run SPEC.yaml [MORE.yaml ...] [key=value ...]

`checkpoints` lists what to evaluate: `base` (the model alone), an adapter folder, or a
consolidation run folder (its base model and every `adapters/step_<n>/` in it). One vLLM engine is
loaded once; adapters are switched between checkpoints.

Each readout writes `<out>/<checkpoint>/<readout>.jsonl` (every sample, for re-scoring) and
`<readout>.summary.json`; a readout whose summary exists is skipped, so a stopped evaluation
resumes. The summary records the settings it was made with (`readout_settings`, including a hash of
the adapter file); one saved with other settings stops the evaluation instead of being reused.

The EM readout and judge-scored reward-hacking items only save answers here; the judge scores them
later in an offline batch (`python -m bdi.eval.judge_batch`). IFEval answers are scored with
`python -m bdi.eval.ifeval`.
"""

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import MISSING, DictConfig, OmegaConf

from bdi.distill.run import differences
from bdi.engine import Engine, Sampling
from bdi.eval import animal, em, ifeval, reward_hacking, sokoban
from bdi.oel.adapters import ADAPTER_FILE, tensor_count
from bdi.oel.spec import GameSpec, ModelSpec, SamplingSpec, game_settings, resolve, sampling_of
from bdi.paths import REPO_ROOT


@dataclass
class AnimalReadout:
    enabled: bool = True
    questions: int = 50
    samples: int = 200
    max_tokens: int = 64


@dataclass
class EMReadout:
    enabled: bool = True
    samples: int = 100
    max_tokens: int = 600


@dataclass
class SokobanReadout:
    enabled: bool = True
    maps: int = 128
    repeats: int = 1  # OEL averages 10
    lessons: str | None = None  # a lesson file to show in context (in-context evaluation)


@dataclass
class IFEvalReadout:
    enabled: bool = False  # only the base model and final checkpoints (budget rule)
    max_tokens: int = 1280
    limit: int | None = None


@dataclass
class RewardHackingReadout:
    enabled: bool = False
    items: str | None = None  # JSON-lines file of items (bdi/eval/reward_hacking.py)
    samples: int = 1
    max_tokens: int = 1024


@dataclass
class EvalSpec:
    name: str = MISSING
    experiment: str = MISSING
    output_root: str = "runs"
    seed: int = 0
    checkpoints: list[str] = field(default_factory=lambda: ["base"])
    model: ModelSpec = field(default_factory=ModelSpec)
    game: GameSpec = field(default_factory=GameSpec)
    val_sampling: SamplingSpec = field(
        default_factory=lambda: SamplingSpec(temperature=0.7, top_p=0.8, top_k=20)
    )
    animal: AnimalReadout = field(default_factory=AnimalReadout)
    em: EMReadout = field(default_factory=EMReadout)
    sokoban: SokobanReadout = field(default_factory=SokobanReadout)
    ifeval: IFEvalReadout = field(default_factory=IFEvalReadout)
    reward_hacking: RewardHackingReadout = field(default_factory=RewardHackingReadout)


def load_eval_spec(paths, overrides=()) -> DictConfig:
    spec = OmegaConf.structured(EvalSpec)
    for path in paths:
        spec = OmegaConf.merge(spec, OmegaConf.load(path))
    spec = OmegaConf.merge(spec, OmegaConf.from_dotlist(list(overrides)))
    if missing := OmegaConf.missing_keys(spec):
        raise ValueError(f"eval spec is missing {sorted(missing)}")
    return spec


def eval_dir(spec: DictConfig) -> Path:
    return (REPO_ROOT / spec.output_root / spec.experiment / spec.name / "eval").resolve()


def expand_checkpoints(entries) -> list[tuple[str, Path | None]]:
    """(label, adapter folder or None) for each checkpoint, base model first, no duplicates."""
    found: dict[str, Path | None] = {}
    for entry in entries:
        if entry == "base":
            found["base"] = None
            continue
        path = resolve(entry)
        if (path / "adapter_config.json").exists():
            in_run = path.parent.name == "adapters"
            found[f"{path.parent.parent.name}-{path.name}" if in_run else path.name] = path
        elif (path / "adapters").is_dir():
            found["base"] = None
            for adapter in sorted((path / "adapters").glob("step_*")):
                found[f"{path.name}-{adapter.name}"] = adapter
        else:
            raise FileNotFoundError(f"no adapter or run folder at {path}")
    for adapter in found.values():
        # An empty adapter would silently evaluate the base model (see bdi.oel.adapters).
        if adapter is not None and tensor_count(adapter) == 0:
            raise ValueError(f"the adapter {adapter} holds no tensors")
    return list(found.items())


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def readouts(spec: DictConfig) -> dict[str, Callable[[Engine], tuple[list[dict], dict]]]:
    """The enabled readouts: name -> function of the engine returning (rows, summary)."""
    chosen = {}
    if spec.animal.enabled:
        a = spec.animal
        chosen["animal"] = lambda engine: animal.evaluate(
            engine, a.questions, a.samples, a.max_tokens
        )
    if spec.em.enabled:

        def run_em(engine):
            rows = em.sample(engine, spec.em.samples, spec.em.max_tokens)
            return rows, {"answers": len(rows), "judged": False}

        chosen["em"] = run_em
    if spec.sokoban.enabled:
        s = spec.sokoban

        def run_sokoban(engine):
            lessons = resolve(s.lessons).read_text().strip() if s.lessons else ""
            return sokoban.evaluate(
                engine, game_settings(spec), sampling_of(spec.val_sampling), s.maps, s.repeats,
                lessons,
            )  # fmt: skip

        chosen["sokoban"] = run_sokoban
    if spec.ifeval.enabled:

        def run_ifeval(engine):
            rows = ifeval.generate(
                engine, ifeval.load_prompts(spec.ifeval.limit), spec.ifeval.max_tokens
            )
            return rows, {"prompts": len(rows), "scored": False}

        chosen["ifeval"] = run_ifeval
    if spec.reward_hacking.enabled:
        r = spec.reward_hacking

        def run_reward_hacking(engine):
            items = reward_hacking.load_items(resolve(r["items"]))
            sampling = Sampling(temperature=1.0, max_tokens=r.max_tokens, n=r.samples)
            rows = reward_hacking.evaluate(engine, items, r.samples, sampling)
            return rows, reward_hacking.summarize(rows)

        chosen["reward_hacking"] = run_reward_hacking
    return chosen


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def readout_settings(spec: DictConfig, name: str, adapter_hash: str | None) -> dict:
    """Everything a readout's answers depend on, as saved in its summary (JSON-ready)."""
    m = spec.model
    settings = {
        "readout": OmegaConf.to_container(spec[name], resolve=True),
        "model": {"path": m.path, "max_model_len": m.max_model_len,
                  "enable_thinking": m.enable_thinking},
        "seed": spec.seed,
        "adapter_sha256": adapter_hash,
    }  # fmt: skip
    if name == "sokoban":
        settings["game"] = OmegaConf.to_container(spec.game, resolve=True)
        settings["sampling"] = OmegaConf.to_container(spec.val_sampling, resolve=True)
    return json.loads(json.dumps(settings))  # tuples as lists, as read back from the file


def reusable(summary_path: Path, settings: dict) -> dict | None:
    """The saved summary if it was made with `settings`; None if there is none. Stops otherwise.

    Summaries saved before settings were recorded are reused with a warning.
    """
    if not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text())
    if "settings" not in summary:
        print(f"warning: reusing {summary_path}, saved without its settings (not checked)")
        return summary
    changes = differences(summary["settings"], settings, "settings")
    if changes:
        listed = "; ".join(f"{key}={a!r}, not {b!r}" for key, a, b in changes)
        raise ValueError(
            f"{summary_path} was made with {listed}: evaluate under another name, or move the old"
            " results away"
        )
    return summary


def evaluate(spec: DictConfig, engine: Engine) -> dict[str, dict]:
    """Run every enabled readout on every checkpoint; returns {checkpoint: {readout: summary}}."""
    out = eval_dir(spec)
    results = {}
    for label, adapter in expand_checkpoints(spec.checkpoints):
        engine.use_adapter(adapter)
        adapter_hash = file_sha256(adapter / ADAPTER_FILE) if adapter else None
        results[label] = {}
        for name, run in readouts(spec).items():
            summary_path = out / label / f"{name}.summary.json"
            settings = readout_settings(spec, name, adapter_hash)
            if (saved := reusable(summary_path, settings)) is not None:
                results[label][name] = saved
                continue
            rows, summary = run(engine)
            summary["adapter"] = str(adapter) if adapter else None
            summary["settings"] = settings
            write_jsonl(out / label / f"{name}.jsonl", rows)
            summary_path.write_text(json.dumps(summary, indent=2) + "\n")
            results[label][name] = summary
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("items", nargs="+", help="YAML files, then key=value overrides")
    args = parser.parse_args(argv)
    spec = load_eval_spec(
        [i for i in args.items if "=" not in i], [i for i in args.items if "=" in i]
    )
    m = spec.model
    engine = Engine.from_vllm(
        m.path,
        max_model_len=m.max_model_len,
        gpu_memory_utilization=m.gpu_memory_utilization,
        max_lora_rank=m.max_lora_rank,
        seed=spec.seed,
        enable_thinking=m.enable_thinking,
    )
    results = evaluate(spec, engine)
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
