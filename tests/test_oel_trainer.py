"""GamePrefixTrainer end to end: real tokenizer, dataset, prefixes, lessons and loss; fake vLLM.

As tests/test_trainer_loop.py does for E0: only vLLM and the Ray workers are replaced; the actor
runs in-process on a tiny model with Qwen3's vocabulary. Needs torch and verl (the gpu group, or
the CPU environment of scripts/cpu_test_env.sh); skipped otherwise.
"""

import copy
import json
from pathlib import Path
from statistics import fmean

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl.trainer.ppo.ray_trainer")

import pyarrow.parquet as pq  # noqa: E402
from distill_helpers import LocalWorkerGroup, actor  # noqa: E402
from fakes import fake_engine, game_and_lessons, qwen3_tokenizer, write_fake_adapter  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402
from verl import DataProto  # noqa: E402
from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler  # noqa: E402
from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role  # noqa: E402
from verl.utils.dataset.rl_dataset import collate_fn  # noqa: E402
from verl.utils.device import get_device_name  # noqa: E402
from verl.utils.torch_functional import get_response_mask  # noqa: E402

from bdi.engine import Sampling  # noqa: E402
from bdi.oel import games, lineage, prefixes  # noqa: E402
from bdi.oel.consolidate import load_lesson_sets, prepare  # noqa: E402
from bdi.oel.context import LessonSampler  # noqa: E402
from bdi.oel.spec import build_consolidate_verl_config, load_consolidate_spec  # noqa: E402
from bdi.oel.trainer import GamePrefixTrainer  # noqa: E402
from bdi.paths import REPO_ROOT  # noqa: E402

pytestmark = pytest.mark.usefixtures("torch_process_group", "cpu_memory_logging")

LESSONS = ["- EXPERIENCE ITEM: Push boxes onto goals.", "- EXPERIENCE ITEM: Avoid corners."]
RESPONSE_LENGTH = 16


class FakeRollout(LocalWorkerGroup):
    """The actor/rollout worker group with vLLM replaced; records what the teacher is shown."""

    world_size = 1

    def __init__(
        self, student_actor, teacher_actor, tokenizer, answers=(("I push it. [right]", True),)
    ):
        """`answers`: (text, ends by itself) pairs, given to the prompts in turn."""
        super().__init__(student_actor)
        self.answers = answers
        self.inject_candidate = None  # a token id forced into the student's top-k, if set
        self.trained_candidates = []
        self.teacher = LocalWorkerGroup(teacher_actor)
        self.tokenizer = tokenizer
        self.teacher_prompts, self.student_prompts, self.saved_steps = [], [], []
        self.released = 0

    def compute_log_prob(self, data):
        output = super().compute_log_prob(data)
        if (
            self.inject_candidate is not None
            and data.meta_info.get("return_all_logits")
            and "kl_topk_indices" not in data.batch.keys()
        ):  # the student's top-k ids (as floats): make the last one the injected token
            output.batch["old_log_probs"][..., -1] = float(self.inject_candidate)
        return output

    def update_actor(self, data):
        self.trained_candidates.append(data.batch["kl_topk_indices"].clone())
        return super().update_actor(data)

    def compute_ref_log_prob(self, data):
        self.teacher_prompts += self.tokenizer.batch_decode(
            data.batch["prompts"], skip_special_tokens=True
        )
        return self.teacher.compute_ref_log_prob(data)

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Layout copied from verl's vLLM rollout (vllm_rollout_spmd.generate_sequences)."""
        eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        texts = self.tokenizer.batch_decode(prompts.batch["input_ids"], skip_special_tokens=True)
        self.student_prompts += texts
        rows = []
        for i in range(len(texts)):
            text, ends = self.answers[i % len(self.answers)]
            answer = self.tokenizer.encode(text, add_special_tokens=False)
            answer = answer + [eos] if ends else (answer * RESPONSE_LENGTH)[:RESPONSE_LENGTH]
            rows.append(answer + [self.tokenizer.pad_token_id] * (RESPONSE_LENGTH - len(answer)))
        responses = torch.tensor(rows)
        idx = prompts.batch["input_ids"]
        prompt_mask = prompts.batch["attention_mask"]
        positions = prompts.batch["position_ids"]
        response_mask = get_response_mask(
            response_id=responses, eos_token=eos, dtype=prompt_mask.dtype
        )
        offsets = torch.arange(1, RESPONSE_LENGTH + 1)
        return DataProto.from_dict(
            tensors={
                "prompts": idx,
                "responses": responses,
                "input_ids": torch.cat([idx, responses], dim=-1),
                "attention_mask": torch.cat([prompt_mask, response_mask], dim=-1),
                "position_ids": torch.cat([positions, positions[:, -1:] + offsets], dim=-1),
            }
        )

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        self.saved_steps.append(global_step)
        (Path(local_path) / "lora_adapter").mkdir(parents=True)
        (Path(local_path) / "lora_adapter/adapter_model.safetensors").write_bytes(b"adapter")
        (Path(local_path) / "lora_adapter/adapter_config.json").write_text("{}")
        (Path(local_path) / "model_world_size_1_rank_0.pt").write_bytes(b"base weights")

    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        pass

    def release_cached_memory(self):
        """AdapterExportWorker's method (one result per rank)."""
        self.released += 1
        return [0.0]

    def export_lora_adapter(self, path):
        """AdapterExportWorker's method (one result per rank); the real one needs FSDP."""
        write_fake_adapter(path, tensors=2)
        return [2]


def frozen_inputs(tmp_path, tokenizer) -> Path:
    """Real prefixes from fake-played deploy games (2 steps of 2 games), two lesson sets, frozen."""
    engine = fake_engine(tokenizer, game_and_lessons)
    played = prefixes.deploy(
        engine, games.GameSettings(), tmp_path / "deploy", 1, 2, 2, 4,
        Sampling(temperature=0.7), Sampling(temperature=0.7, top_p=0.8, top_k=20),
    )  # fmt: skip
    prefixes.write_prefixes(prefixes.prefix_rows(played), tmp_path / "deploy/prefixes.parquet")
    files = {"prefixes.parquet": tmp_path / "deploy/prefixes.parquet"}
    for i, text in enumerate(LESSONS):
        (tmp_path / f"lessons_{i}.txt").write_text(text)
        files[f"lessons/chain_{i}.txt"] = tmp_path / f"lessons_{i}.txt"
    return lineage.freeze(files, tmp_path / "frozen")


def test_consolidation_trains_logs_token_statistics_and_snapshots_adapters(tmp_path):
    tokenizer = qwen3_tokenizer()
    manifest = frozen_inputs(tmp_path, tokenizer)
    overrides = [
        f"output_root={tmp_path}", f"data.frozen={manifest}", "objective.topk=16",
        "verl.data.train_batch_size=2",
        "verl.data.max_prompt_length=2048", f"verl.data.max_response_length={RESPONSE_LENGTH}",
        "verl.trainer.total_training_steps=2", "verl.trainer.save_freq=2",
    ]  # fmt: skip
    spec = load_consolidate_spec([REPO_ROOT / "configs/e1/consolidate.yaml"], overrides)
    config = build_consolidate_verl_config(spec)
    OmegaConf.resolve(config)
    with open_dict(config):
        config.data.dataloader_num_workers = 0
    out = prepare(spec, config)

    torch.manual_seed(0)
    model_config = Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
    )  # fmt: skip
    student = Qwen2ForCausalLM(model_config).to(get_device_name())
    teacher = copy.deepcopy(student)

    dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, None)
    trainer = GamePrefixTrainer(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping={Role.ActorRollout: object},
        resource_pool_manager=ResourcePoolManager({"pool": [1]}, {Role.ActorRollout: "pool"}),
        train_dataset=dataset,
        val_dataset=dataset,
        collate_fn=collate_fn,
        train_sampler=create_rl_sampler(config.data, dataset),
        device_name="cpu",
        spec=spec,
        lesson_sets=load_lesson_sets(spec, tokenizer),
    )
    # Micro-batches of one sequence, and a mini-batch larger than any step's batch: one optimizer
    # step per training step, as with ppo_mini_batch_size=100000 in configs/e1/consolidate.yaml.
    student_actor = actor(student, topk=16, lr=1e-3, batch_size=1)
    student_actor.config.ppo_mini_batch_size = 100000
    rollout = FakeRollout(student_actor, actor(teacher, topk=16, batch_size=1), tokenizer)
    trainer.actor_rollout_wg = rollout
    assert trainer.ref_in_actor  # LoRA: the teacher is the actor with its adapter off
    step_rows = prefixes.rows_by_step(tmp_path / "frozen/prefixes.parquet")
    trainer.fit()

    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2]
    last = rows[-1]
    assert {"train/token_kl", "train/token_kl_renorm", "train/role_share/action",
            "train/teacher_entropy", "actor/policy_loss", "timing_s/save"} <= set(last)  # fmt: skip
    # The logged per-token KL is the loss verl minimised (same weights, same candidates).
    assert last["train/token_kl"] == pytest.approx(last["actor/policy_loss"], rel=0.05, abs=1e-4)
    assert last["train/action_rate"] == 1.0

    # The teacher saw one of the lesson sets in OEL's framing; the student never did.
    assert all("Given experience for rules or strategies" in p for p in rollout.teacher_prompts)
    assert any(LESSONS[0] in p for p in rollout.teacher_prompts)
    assert not any("Given experience" in p for p in rollout.student_prompts)
    # Step k trained on exactly the turns of deploy step k's games.
    responses = [json.loads(line) for line in (out / "train_responses.jsonl").open()]
    for step in (1, 2):
        mine = [r for r in responses if r["step"] == step]
        assert sorted(r["prefix"] for r in mine) == step_rows[step]
        assert [r["lesson_set"] for r in mine] == LessonSampler(LESSONS, 1).draw(step, len(mine))
    assert len(rollout.student_prompts) == sum(len(v) for v in step_rows.values())

    table = pq.read_table(out / "token_stats/step_000001.parquet").to_pandas()
    assert len(table) == round(rows[0]["train/response_length"] * len(step_rows[1]))
    assert set(table["role"]) == {"reasoning", "action", "after"}
    assert {"kl", "kl_renorm", "teacher_entropy", "student_entropy", "token_id"} <= set(table)
    assert (out / "adapters/step_000002/adapter_model.safetensors").exists()
    assert json.loads((out / "finished.json").read_text()) == {"step": 2}


def templated_run(tmp_path, extra, answers):
    """A two-step consolidation with answer template v1 and `extra` overrides; fake answers."""
    from bdi.oel.answer_template import dataset_tokenizer

    tokenizer = qwen3_tokenizer()
    manifest = frozen_inputs(tmp_path, tokenizer)
    overrides = [
        f"output_root={tmp_path}", f"data.frozen={manifest}", "objective.topk=16",
        "data.answer_template=v1", *extra,
        "verl.data.train_batch_size=2",
        "verl.data.max_prompt_length=2048", f"verl.data.max_response_length={RESPONSE_LENGTH}",
        "verl.trainer.total_training_steps=2", "verl.trainer.save_freq=2",
    ]  # fmt: skip
    spec = load_consolidate_spec([REPO_ROOT / "configs/e1/consolidate.yaml"], overrides)
    config = build_consolidate_verl_config(spec)
    OmegaConf.resolve(config)
    with open_dict(config):
        config.data.dataloader_num_workers = 0
    out = prepare(spec, config)

    torch.manual_seed(0)
    model_config = Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
    )  # fmt: skip
    student = Qwen2ForCausalLM(model_config).to(get_device_name())
    teacher = copy.deepcopy(student)
    dataset = create_rl_dataset(
        config.data.train_files, config.data, dataset_tokenizer(tokenizer, "v1"), None
    )
    trainer = GamePrefixTrainer(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping={Role.ActorRollout: object},
        resource_pool_manager=ResourcePoolManager({"pool": [1]}, {Role.ActorRollout: "pool"}),
        train_dataset=dataset,
        val_dataset=dataset,
        collate_fn=collate_fn,
        train_sampler=create_rl_sampler(config.data, dataset),
        device_name="cpu",
        spec=spec,
        lesson_sets=load_lesson_sets(spec, tokenizer),
    )
    renorm = spec.objective.renorm_topk
    student_actor = actor(student, topk=16, lr=1e-3, batch_size=1)
    student_actor.config.ppo_mini_batch_size = 100000
    student_actor.config.kl_renorm_topk = renorm
    teacher_actor = actor(teacher, topk=16, batch_size=1)
    teacher_actor.config.kl_renorm_topk = renorm
    rollout = FakeRollout(student_actor, teacher_actor, tokenizer, answers)
    trainer.actor_rollout_wg = rollout
    step_rows = prefixes.rows_by_step(tmp_path / "frozen/prefixes.parquet")
    return out, trainer, rollout, step_rows, tokenizer


def test_answer_template_and_filter(tmp_path):
    """Template v1 with the filter: both views get the format; only finished, formatted answers
    are scored by the teacher and trained on; every answer is still logged."""
    answers = (
        (" Push.\nAnswer: [right]", True),  # kept
        (" I push it. [right]", True),  # no "Answer:" line: dropped
        (" The box is to the right of me and", False),  # cut off at the limit: dropped
    )
    out, trainer, rollout, step_rows, _ = templated_run(
        tmp_path, ["data.answer_filter=true"], answers
    )
    trainer.fit()

    assert all(p.endswith("assistant\nReasoning:") for p in rollout.student_prompts)
    assert all("Use this format:" in p for p in rollout.student_prompts + rollout.teacher_prompts)
    responses = [json.loads(line) for line in (out / "train_responses.jsonl").open()]
    assert len(responses) == sum(len(v) for v in step_rows.values())  # all logged
    for step in (1, 2):
        mine = [r for r in responses if r["step"] == step]
        expected = [i % 3 == 0 for i in range(len(mine))]
        assert [r["kept"] for r in mine] == expected
        assert [r["finished"] for r in mine] == [i % 3 != 2 for i in range(len(mine))]
        # Lesson sets are drawn for every prefix, as without the filter.
        assert [r["lesson_set"] for r in mine] == LessonSampler(LESSONS, 1).draw(step, len(mine))
    # The teacher scored only the kept answers (each scoring pass logs one prompt per row).
    kept = sum(r["kept"] for r in responses)
    assert len(rollout.teacher_prompts) in (kept, 2 * kept)  # one or two scoring passes
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["train/kept_share"] == pytest.approx(
        fmean(r["kept"] for r in responses if r["step"] == 1)
    )
    assert "actor/policy_loss" in rows[0]


def test_free_tokens_leave_the_loss(tmp_path):
    """With free tokens, "Answer" and the end-of-turn token never reach the loss as candidates."""
    from bdi.distill.objective import free_token_ids

    extra = ["objective.renorm_topk=true", "objective.free_tokens=[Answer,<|im_end|>]"]
    out, trainer, rollout, _, tokenizer = templated_run(
        tmp_path, extra, ((" Push.\nAnswer: [right]", True),)
    )
    free = free_token_ids(tokenizer, ["Answer", "<|im_end|>"])
    assert trainer.free_ids == free
    rollout.inject_candidate = tokenizer.convert_tokens_to_ids("<|im_end|>")
    trainer.fit()

    assert len(rollout.trained_candidates) == 2
    for candidates in rollout.trained_candidates:
        assert not torch.isin(candidates, torch.tensor(free)).any()
        assert (candidates[..., -1] == -1).all()  # the injected end-of-turn token was dropped
    # No KL-equals-loss check here: on this near-uniform tiny model the renormalised KL is ~1e-4,
    # below the bfloat16 rounding of the actor's loss on CPU. On the real runs the two agree
    # within 0.3% with free tokens (owl-after_lessons-lessonsTrue-s42-tplv2-free, step 1: logged
    # 1.0597, loss 1.0603); the first test of this file checks it without renormalisation.
