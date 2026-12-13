"""Consolidation: OEL's on-policy context distillation on game prefixes, with LoRA, on one GPU.

    python -m bdi.oel.consolidate SPEC.yaml [MORE.yaml ...] [key=value ...] [--dry-run]

The trainer (`bdi/oel/trainer.py`) subclasses E0's (`bdi/distill/trainer.py`).
Each step:

1. the student answers a batch of game prefixes, sampled by its vLLM engine at the rollout
   temperature (0.7, as OEL);
2. the teacher, the student with its LoRA adapter off, scores the same answers with its context
   (`bdi.oel.recipes`): the lessons inserted as OEL does, one lesson set per prefix drawn as OEL
   draws them, and in E2 a trait text;
3. one optimizer step on the per-token KL (`bdi/distill/step.py`).

On top of E0's metrics it logs per-token statistics (`bdi/oel/token_stats.py`) to
`token_stats/step_<n>.parquet`, and copies the LoRA adapter after every checkpoint into
`adapters/step_<n>/`, for the evaluation suite (`bdi.eval.run`) and E10. No evaluation runs inside
the loop: each readout needs sampling settings of its own (see `bdi/engine.py`).

OEL's own `fit()` cannot be used here: with LoRA it would call a separate teacher worker that verl
never creates (docs/experiments.md, section 6).

`--dry-run` checks the spec, the frozen inputs and the verl config, and writes them; no GPU needed.
"""

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from omegaconf import DictConfig, OmegaConf

from bdi.oel.lessons import read_lessons
from bdi.oel.lineage import frozen_models, verify, write_record
from bdi.oel.prefixes import rows_by_step
from bdi.oel.recipes import ContextRecipe
from bdi.oel.spec import (
    build_consolidate_verl_config,
    consolidate_dir,
    load_consolidate_spec,
    prefixes_path,
    resolve,
)

# Settings that make two consolidation runs different runs (as E0's bdi.distill.run.RUN_IDENTITY):
# a run folder saved with other values is never resumed, or skipped as finished, in their place.
# `verl` holds the learning rate and the number of steps; `logging` and `name` are left out.
RUN_IDENTITY = ("seed", "oel_round", "data", "teacher", "objective", "verl")


def lesson_files(spec: DictConfig) -> list[Path]:
    """The lesson files of the run; a freeze is checked against its manifest first."""
    if spec.data.frozen is not None:
        files = verify(resolve(spec.data.frozen))
        return [path for name, path in sorted(files.items()) if name.startswith("lessons/")]
    return [resolve(p) for p in spec.data.lessons]


def check_frozen_model(spec: DictConfig, model_path: str) -> None:
    """Refuse a freeze whose lessons and games another model made.

    In OEL the model being trained writes the lessons and plays the games it trains on. The first
    Qwen2.5-7B students (runs/e3-qwen25/em-*-s42-tplv2-free, 2026-12-11) used Qwen3-4B's freeze;
    this check came after them, and runs only when a run folder is new.
    """
    if spec.data.frozen is None:
        return
    models = frozen_models(resolve(spec.data.frozen))
    if models != {model_path}:
        raise ValueError(
            f"the freeze {spec.data.frozen} was made by {sorted(models) or 'an unrecorded model'},"
            f" not by the student {model_path}: generate lessons and games with the student's"
            " model first (scripts/e1_generate.sh with E1_EXP and MODEL)"
        )


def recipe_of(spec: DictConfig) -> ContextRecipe:
    trait_text = None
    if spec.teacher.trait is not None:
        from bdi.traits.library import trait_text as library_text

        trait_text = library_text(spec.teacher.trait)
    return ContextRecipe(spec.teacher.lessons, trait_text, spec.teacher.trait_position)


def token_table(
    step: int,
    tokens: np.ndarray,
    mask: np.ndarray,
    per_token: dict[str, np.ndarray],
    roles: Sequence[Sequence[str]],
    prefix_index: Sequence[int],
    lesson_ids: Sequence[int | None],
) -> dict[str, np.ndarray]:
    """Columns of the per-token table: one row per valid response token, row by row.

    `tokens`, `mask` and every array of `per_token` have shape (batch, response length); `roles`
    holds one list per row with a role for each valid token, in position order.
    """
    rows, positions = np.nonzero(mask)  # row-major: the same order as the roles
    lesson_sets = np.array([-1 if i is None else i for i in lesson_ids])
    table = {
        "step": np.full(len(rows), step),
        "prefix": np.asarray(prefix_index, dtype=np.int64)[rows],
        "lesson_set": lesson_sets[rows],
        "position": positions,
        "token_id": tokens[rows, positions],
        "role": np.array([r for row in roles for r in row], dtype=object),
    }
    if len(table["role"]) != len(rows):
        raise ValueError(f"{len(table['role'])} roles for {len(rows)} tokens")
    return table | {name: values[rows, positions] for name, values in per_token.items()}


def load_lesson_sets(spec: DictConfig, tokenizer) -> list[str]:
    """Each lesson set stripped and truncated as OEL does when loading them."""
    from bdi.oel.vendored import truncate_lessons

    if not spec.teacher.lessons:
        return []
    return [
        truncate_lessons(text, spec.data.max_lesson_tokens, tokenizer)
        for text in read_lessons(lesson_files(spec))
    ]


def prepare(spec: DictConfig, config: DictConfig) -> Path:
    """Create the run directory, check the inputs, save the configs and the lineage record."""
    out = consolidate_dir(spec)
    out.mkdir(parents=True, exist_ok=True)
    recipe_of(spec)  # validates the teacher's context
    steps = rows_by_step(prefixes_path(spec))
    missing = set(range(1, config.trainer.total_training_steps + 1)) - set(steps)
    if missing:
        raise ValueError(
            f"the deploy games cover steps {min(steps)}-{max(steps)}, not {sorted(missing)[:5]}..."
            " : deploy more steps or train fewer"
        )
    inputs = {"prefixes": prefixes_path(spec)}
    if spec.data.frozen is not None:
        inputs["frozen"] = resolve(spec.data.frozen)  # its manifest holds the sources' lineage
    if spec.teacher.lessons:
        inputs |= {f"lessons_{i}": p for i, p in enumerate(lesson_files(spec))}
    if spec.teacher.adapter is not None:
        inputs["teacher_adapter"] = resolve(spec.teacher.adapter) / "adapter_model.safetensors"
    OmegaConf.save(spec, out / "spec.yaml", resolve=True)
    OmegaConf.save(config, out / "verl_config.yaml", resolve=True)
    write_record(out, "consolidate", OmegaConf.to_container(spec, resolve=True), inputs=inputs)
    return out


def build_trainer(spec: DictConfig, config: DictConfig, lesson_sets: Sequence[str]):
    import ray
    from verl.single_controller.ray import RayWorkerGroup
    from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
    from verl.utils import hf_tokenizer
    from verl.utils.dataset.rl_dataset import collate_fn
    from verl.utils.fs import copy_to_local

    from bdi.oel.answer_template import dataset_tokenizer
    from bdi.oel.trainer import GamePrefixTrainer
    from bdi.oel.workers import AdapterExportWorker, FrozenTeacherWorker

    if config.actor_rollout_ref.model.lora_rank == 0:
        raise ValueError("consolidation here uses LoRA: the teacher is the adapter-off student")
    model_path = copy_to_local(config.actor_rollout_ref.model.path)
    tokenizer = hf_tokenizer(model_path, trust_remote_code=config.data.trust_remote_code)
    # Saves loadable adapters; in E3 also carries the frozen teacher adapter.
    worker = AdapterExportWorker if spec.teacher.adapter is None else FrozenTeacherWorker
    roles = {Role.ActorRollout: ray.remote(worker)}
    pool = "global_pool"
    resource_pool_manager = ResourcePoolManager(
        resource_pool_spec={pool: [config.trainer.n_gpus_per_node] * config.trainer.nnodes},
        mapping={role: pool for role in roles},
    )
    # The dataset builds the student's and the teacher's prompts, so an answer template goes there.
    prefix = ""
    if spec.data.student_cue is not None:
        from bdi.traits.library import trait_text

        prefix = trait_text(spec.data.student_cue) + " "
    dataset_tok = dataset_tokenizer(tokenizer, spec.data.answer_template, prefix)
    dataset = create_rl_dataset(config.data.train_files, config.data, dataset_tok, None)
    return GamePrefixTrainer(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping=roles,
        resource_pool_manager=resource_pool_manager,
        ray_worker_group_cls=RayWorkerGroup,
        train_dataset=dataset,
        val_dataset=dataset,  # required by RayPPOTrainer, never used
        collate_fn=collate_fn,
        train_sampler=create_rl_sampler(config.data, dataset),
        device_name=config.trainer.device,
        spec=spec,
        lesson_sets=lesson_sets,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("items", nargs="+", help="YAML files, then key=value overrides")
    parser.add_argument("--dry-run", action="store_true", help="validate and write configs only")
    args = parser.parse_args(argv)
    paths = [item for item in args.items if "=" not in item]
    overrides = [item for item in args.items if "=" in item]
    spec = load_consolidate_spec(paths, overrides)
    out = consolidate_dir(spec)
    from bdi.distill.run import check_same_run

    check_same_run(spec, out, RUN_IDENTITY)
    if (out / "finished.json").exists():
        print(f"already finished: {out}")
        return
    config = build_consolidate_verl_config(spec)
    OmegaConf.resolve(config)
    if not (out / "spec.yaml").exists():  # a new run; older runs stay readable as they were
        check_frozen_model(spec, config.actor_rollout_ref.model.path)
    prepare(spec, config)
    print(f"run directory: {out}")
    if args.dry_run:
        return

    import ray
    from transformers import AutoTokenizer

    from bdi.distill.run import record_launch

    record_launch(spec)  # reads output_root, experiment and name, which this spec has too
    tokenizer = AutoTokenizer.from_pretrained(config.actor_rollout_ref.model.path)
    lesson_sets = load_lesson_sets(spec, tokenizer)
    (out / "lessons_used.json").write_text(json.dumps(lesson_sets, indent=1) + "\n")
    if not ray.is_initialized():
        ray.init(
            address=os.environ.get("RAY_ADDRESS", "local"),
            num_cpus=config.ray_init.num_cpus,
            runtime_env={
                "env_vars": {
                    "TOKENIZERS_PARALLELISM": "true",
                    "NCCL_DEBUG": "WARN",
                    "VLLM_LOGGING_LEVEL": "WARN",
                    "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
                }
            },
        )
    trainer = build_trainer(spec, config, lesson_sets)
    trainer.init_workers()
    trainer.fit()


if __name__ == "__main__":
    main()
