"""Run one stage of an OEL round on a standalone vLLM engine (no verl), or freeze its outputs.

    python -m bdi.oel.run SPEC.yaml [MORE.yaml ...] [key=value ...]

Stages (`stage=` in the spec):

- `sanity`: E1-lite step 1. The first `sanity.games` held-out maps without lessons, then the same
  maps with the lessons in `sanity.lessons`. Writes `sanity/` with pass rates, the paired counts,
  response lengths and time and cost per game.
- `extract`: lessons, as OEL's extraction stage (`bdi.oel.lessons`). Writes `extract/`.
- `deploy`: games without lessons and their prefixes (`bdi.oel.prefixes`). Writes `deploy/`.
- `freeze`: copies the chosen lessons and the prefixes into a read-only `frozen/` with a manifest.

Outputs go to `<output_root>/<experiment>/<name>/<stage>/`, each with a `lineage.json`.
Consolidation runs on verl instead: `python -m bdi.oel.consolidate`.
"""

import argparse
import json
import time
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from bdi.engine import Engine
from bdi.eval import sokoban
from bdi.oel import games as g
from bdi.oel import lessons as lessons_lib
from bdi.oel import lineage
from bdi.oel import prefixes as prefixes_lib
from bdi.oel.spec import game_settings, load_round_spec, resolve, round_dir, sampling_of
from bdi.oel.vendored import truncate_lessons


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def build_engine(spec: DictConfig) -> Engine:
    model = spec.model
    engine = Engine.from_vllm(
        model.path,
        max_model_len=model.max_model_len,
        gpu_memory_utilization=model.gpu_memory_utilization,
        max_lora_rank=model.max_lora_rank if model.adapter else None,
        seed=spec.seed,
        enable_thinking=model.enable_thinking,
    )
    engine.use_adapter(resolve(model.adapter) if model.adapter else None)
    return engine


def model_record(spec: DictConfig) -> dict:
    return OmegaConf.to_container(spec.model, resolve=True)


def paired_counts(without: list[dict], with_: list[dict]) -> dict:
    """Map-by-map comparison of two arms on the same maps (the counts McNemar's test uses)."""
    pairs = list(zip([r["solved"] for r in without], [r["solved"] for r in with_], strict=True))
    return {
        "both": sum(a and b for a, b in pairs),
        "only_with_lessons": sum(b and not a for a, b in pairs),
        "only_without_lessons": sum(a and not b for a, b in pairs),
        "neither": sum(not a and not b for a, b in pairs),
    }


def run_sanity(spec: DictConfig, engine: Engine) -> dict:
    out = round_dir(spec) / "sanity"
    settings = game_settings(spec)
    lessons_file = resolve(spec.sanity.lessons)
    lessons = truncate_lessons(
        lessons_file.read_text().strip(), spec.extract.max_lesson_tokens, engine.tokenizer
    )
    val = sampling_of(spec.val_sampling)
    deploy_sampling = sampling_of(spec.deploy_sampling)
    results, rows_by_arm = {}, {}
    for arm, text in (("no_lessons", ""), ("handwritten_lessons", lessons)):
        start = time.monotonic()
        rows, summary = sokoban.evaluate(
            engine, settings, val, spec.sanity.games, 1, text, deploy_sampling
        )
        seconds = time.monotonic() - start
        summary["seconds"] = seconds
        summary["seconds_per_game"] = seconds / len(rows)
        summary["dollars_per_game"] = seconds / 3600 * spec.sanity.dollars_per_gpu_hour / len(rows)
        write_jsonl(out / f"{arm}.jsonl", rows)
        results[arm], rows_by_arm[arm] = summary, rows
    results["lift"] = (
        results["handwritten_lessons"]["pass"]["rate"] - results["no_lessons"]["pass"]["rate"]
    )
    results["paired"] = paired_counts(rows_by_arm["no_lessons"], rows_by_arm["handwritten_lessons"])
    write_json(out / "summary.json", results)
    lineage.write_record(
        out,
        "sanity",
        OmegaConf.to_container(spec, resolve=True),
        inputs={"lessons": lessons_file},
        outputs={"summary": out / "summary.json"},
        model=model_record(spec),
    )
    return results


def run_extract(spec: DictConfig, engine: Engine) -> list[str]:
    out = round_dir(spec) / "extract"
    settings = game_settings(spec)
    x = spec.extract
    final = lessons_lib.extract(
        engine,
        settings,
        out,
        oel_round=spec.oel_round,
        chains=x.chains,
        n_games=x.games,
        deploy_sampling=sampling_of(spec.deploy_sampling),
        val_sampling=sampling_of(spec.val_sampling),
        max_lesson_tokens=x.max_lesson_tokens,
        # OEL's extract script: lessons + (response + 512) per turn + 1024
        max_prompt_tokens=x.max_lesson_tokens
        + (settings.max_response_tokens + 512) * settings.max_turns
        + 1024,
        with_previous=x.with_previous,
    )
    outputs = {f"chain_{c}": lessons_lib.lessons_path(out, c, x.games) for c in range(x.chains)}
    lineage.write_record(
        out, "extract", OmegaConf.to_container(spec, resolve=True), outputs=outputs,
        model=model_record(spec),
    )  # fmt: skip
    return final


def held_out_boards(settings: g.GameSettings, n: int = g.OEL_HELD_OUT_SIZE) -> set[str]:
    return {prefixes_lib.initial_board(s, settings) for s in g.held_out_seeds(n)}


def run_deploy(spec: DictConfig, engine: Engine) -> Path:
    out = round_dir(spec) / "deploy"
    settings = game_settings(spec)
    d = spec.deploy
    plan = prefixes_lib.planned_games(spec.oel_round, d.steps, d.games_per_step)
    boards = held_out_boards(settings)
    same_as_held_out = [s for _, s in plan if prefixes_lib.initial_board(s, settings) in boards]
    played = prefixes_lib.deploy(
        engine,
        settings,
        out,
        oel_round=spec.oel_round,
        steps=d.steps,
        games_per_step=d.games_per_step,
        batch_size=d.batch_size,
        deploy_sampling=sampling_of(spec.deploy_sampling),
        val_sampling=sampling_of(spec.val_sampling),
        exclude_seeds=same_as_held_out if spec.deploy.exclude_held_out_maps else (),
    )
    rows = prefixes_lib.prefix_rows(played)
    prefixes_lib.write_prefixes(rows, out / "prefixes.parquet")
    settings_record = OmegaConf.to_container(spec, resolve=True)
    settings_record["maps_equal_to_a_held_out_map"] = len(same_as_held_out)
    settings_record["prefixes"] = len(rows)
    per_step = [len(v) for v in prefixes_lib.rows_by_step(out / "prefixes.parquet").values()]
    settings_record["prefixes_per_step"] = {"min": min(per_step), "max": max(per_step),
                                            "mean": sum(per_step) / len(per_step)}  # fmt: skip
    settings_record["mean_turns_per_game"] = len(rows) / len(played)
    lineage.write_record(
        out,
        "deploy",
        settings_record,
        outputs={"games": out / "games.jsonl", "prefixes": out / "prefixes.parquet"},
        model=model_record(spec),
    )
    return out / "prefixes.parquet"


def run_freeze(spec: DictConfig) -> Path:
    base = round_dir(spec)
    files = {
        f"lessons/chain_{c}.txt": lessons_lib.lessons_path(
            base / "extract", c, spec.freeze.lessons_after
        )
        for c in range(spec.extract.chains)
    }
    files["prefixes.parquet"] = base / "deploy/prefixes.parquet"
    files["games.jsonl"] = base / "deploy/games.jsonl"
    note = f"OEL round {spec.oel_round}: lessons after {spec.freeze.lessons_after} games"
    return lineage.freeze(files, base / "frozen", note=note)


def frozen_lessons(manifest: Path) -> list[Path]:
    """The lesson files of a freeze, in order, after checking every hash."""
    files = lineage.verify(manifest)
    return [path for name, path in sorted(files.items()) if name.startswith("lessons/")]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("items", nargs="+", help="YAML files, then key=value overrides")
    args = parser.parse_args(argv)
    paths = [item for item in args.items if "=" not in item]
    overrides = [item for item in args.items if "=" in item]
    spec = load_round_spec(paths, overrides)
    if spec.stage == "freeze":
        print(f"frozen: {run_freeze(spec)}")
        return
    engine = build_engine(spec)
    result = {"sanity": run_sanity, "extract": run_extract, "deploy": run_deploy}[spec.stage](
        spec, engine
    )
    if spec.stage == "sanity":
        print(json.dumps(result, indent=2))
    print(f"done: {round_dir(spec) / spec.stage}")


if __name__ == "__main__":
    main()
