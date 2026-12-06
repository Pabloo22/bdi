"""`GamePrefixTrainer`: E0's context-distillation trainer, on game prefixes with a game teacher.

See `bdi/oel/consolidate.py` for what a step does. This module imports verl, so it needs the GPU
stack (or the CPU test environment of scripts/cpu_test_env.sh).
"""

from collections.abc import Sequence
from statistics import fmean

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, compute_response_mask
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.debug import marked_timer
from verl.utils.tracking import Tracking

from bdi.distill.batches import build_teacher_batch, stack_prompts
from bdi.distill.objective import free_token_ids
from bdi.distill.spec import objective_of
from bdi.distill.step import score_and_update
from bdi.distill.trainer import ContextDistillationTrainer, drop_rows_after, write_jsonl
from bdi.oel.answer_template import follows_format
from bdi.oel.consolidate import recipe_of, token_table
from bdi.oel.context import LessonSampler
from bdi.oel.prefixes import rows_by_step
from bdi.oel.spec import consolidate_dir, prefixes_path
from bdi.oel.token_stats import ROLES, last_action_span, sampled_logprob, token_kl, token_roles


class RecordingWorkerGroup:
    """Forwards to a worker group and keeps what `compute_log_prob` returned.

    `score_and_update` already computes the student's log-probabilities at the candidate tokens;
    keeping them gives the per-token KL without changing bdi/distill/step.py.
    """

    def __init__(self, worker_group):
        self._worker_group = worker_group
        self.log_prob_outputs = []

    def compute_log_prob(self, data):
        output = self._worker_group.compute_log_prob(data)
        self.log_prob_outputs.append(output)
        return output

    def __getattr__(self, name):
        return getattr(self._worker_group, name)


class GamePrefixTrainer(ContextDistillationTrainer):
    def __init__(self, *args, spec: DictConfig, lesson_sets: Sequence[str], **kwargs):
        RayPPOTrainer.__init__(self, *args, **kwargs)  # E0's own __init__ reads E0's spec
        self.spec = spec
        self.objective = objective_of(spec)
        self.free_ids = free_token_ids(self.tokenizer, self.objective.free_tokens)
        self.out_dir = consolidate_dir(spec)
        self.recipe = recipe_of(spec)
        self.lesson_sets = list(lesson_sets)
        self.sampler = None
        if spec.teacher.lessons:
            self.sampler = LessonSampler(self.lesson_sets, spec.oel_round)
        self.teacher_prompt = self.animal = None  # E0 attributes, unused here
        # Step k trains on all turns of deploy step k's games, as OEL does; verl's dataloader
        # (built by RayPPOTrainer) is not used.
        self.step_rows = rows_by_step(prefixes_path(spec))
        if len(self.train_dataset) != sum(len(rows) for rows in self.step_rows.values()):
            raise ValueError("the dataset dropped prefixes (longer than data.max_prompt_length?)")
        if self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes != 1:
            raise ValueError("per-step batches of any size need one GPU (no padding is done)")

    def _batch_for_step(self, step: int) -> dict:
        """All turns of the games played for `step`, collated as verl's dataloader would."""
        if step not in self.step_rows:
            raise ValueError(f"no deploy games for step {step}")
        return collate_fn([self.train_dataset[i] for i in self.step_rows[step]])

    def fit(self):
        tracker = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.global_steps = 0
        self._load_checkpoint()  # sets global_steps when resuming
        for name in ("metrics.jsonl", "train_responses.jsonl"):
            drop_rows_after(self.out_dir / name, self.global_steps)
        last_step = self.total_training_steps
        teacher_hash = self._teacher_hash("start")
        with tqdm(total=last_step, initial=self.global_steps, desc="consolidate") as progress:
            while self.global_steps < last_step:
                self.global_steps += 1
                step = self.global_steps
                metrics = self._train_step(step, self._batch_for_step(step))
                save_freq = self.config.trainer.save_freq
                if step == last_step or (save_freq > 0 and step % save_freq == 0):
                    timing = {}
                    with marked_timer("save", timing):
                        self._save_checkpoint()
                        self._snapshot_adapter(step)
                    metrics["timing_s/save"] = timing["save"]
                self._record(step, metrics, tracker)
                progress.update(1)
        if teacher_hash is not None and self._teacher_hash("end") != teacher_hash:
            raise RuntimeError("the frozen teacher adapter changed during training")
        self._finish()

    def _teacher_hash(self, when: str) -> str | None:
        """E3: hash of the frozen teacher adapter in the worker, appended to teacher_hash.jsonl."""
        if self.spec.teacher.adapter is None:
            return None
        (digest,) = set(self.actor_rollout_wg.teacher_adapter_sha256())
        row = {"when": when, "step": self.global_steps, "sha256": digest}
        write_jsonl(self.out_dir / "teacher_hash.jsonl", [row], mode="a")
        return digest

    def _snapshot_adapter(self, step: int) -> None:
        """Save the step's LoRA adapter to adapters/step_<n>/ for evaluation and E10.

        Not verl's own copy in the checkpoint: in our setup it holds no tensors (bdi.oel.adapters).
        """
        if not self.spec.logging.adapter_snapshots:
            return
        target = self.out_dir / "adapters" / f"step_{step:06d}"
        counts = self.actor_rollout_wg.export_lora_adapter(str(target))
        if not counts or min(counts) == 0:
            raise RuntimeError(f"the LoRA adapter exported to {target} holds no tensors")

    def _lesson_ids(self, step: int, n: int) -> list:
        """The lesson set of each of the step's `n` prefixes, drawn as OEL draws them."""
        return self.sampler.draw(step, n) if self.sampler is not None else [None] * n

    def _teacher_view(self, batch: DataProto, lesson_ids: Sequence) -> DataProto:
        chats = [list(chat) for chat in batch.non_tensor_batch["raw_prompt"]]
        teacher_chats = [
            self.recipe.teacher_messages(chat, "" if i is None else self.lesson_sets[i])
            for chat, i in zip(chats, lesson_ids, strict=True)
        ]
        rows = [self.train_dataset.re_tokenize(chat) for chat in teacher_chats]
        return build_teacher_batch(batch, stack_prompts(rows))

    def _finished(self, batch: DataProto) -> np.ndarray:
        """Per answer: did it end by itself (end-of-turn token) rather than at the length limit?"""
        responses = batch.batch["responses"]
        lengths = batch.batch["response_mask"].sum(dim=-1)
        last = responses.gather(1, (lengths - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
        stops = {self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>")}
        ended = np.array([int(t) in stops for t in last])
        return ended | (lengths < responses.shape[1]).numpy()

    def _train_step(self, step: int, batch_dict: dict) -> dict:
        timing = {}
        batch = DataProto.from_single_dict(batch_dict)
        prompts = batch.pop(
            batch_keys=["input_ids", "attention_mask", "position_ids"],
            non_tensor_batch_keys=["raw_prompt_ids"],
        )
        prompts.meta_info = {"do_sample": True, "validate": False}
        recorder = RecordingWorkerGroup(self.actor_rollout_wg)
        with marked_timer("step", timing):
            with marked_timer("generate", timing):
                rollout = self.actor_rollout_wg.generate_sequences(prompts)
            batch = batch.union(rollout)
            batch.batch["response_mask"] = compute_response_mask(batch)
            # Every answer of the step, before any filtering: what the student wrote.
            texts = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
            finished = self._finished(batch)
            lengths = batch.batch["response_mask"].sum(dim=-1)
            lesson_ids = self._lesson_ids(step, len(texts))  # drawn for all, as OEL
            keep = np.ones(len(texts), dtype=bool)
            if self.spec.data.answer_filter:
                keep = np.array(
                    [follows_format(t, f) for t, f in zip(texts, finished, strict=True)]
                )
            prefixes = batch.non_tensor_batch["index"]
            write_jsonl(
                self.out_dir / "train_responses.jsonl",
                [
                    {
                        "step": step,
                        "prefix": int(p),
                        "lesson_set": i,
                        "response": t,
                        "finished": bool(f),
                        "kept": bool(k),
                    }  # fmt: skip
                    for p, i, t, f, k in zip(
                        prefixes, lesson_ids, texts, finished, keep, strict=True
                    )
                ],
                mode="a",
            )
            metrics = {
                "train/response_length": lengths.float().mean().item(),
                "train/action_rate": fmean(last_action_span(t) is not None for t in texts),
                "train/finished_share": float(finished.mean()),
                "train/kept_share": float(keep.mean()),
            }
            if not keep.any():  # nothing to learn from: no update this step
                metrics |= {f"timing_s/{name}": seconds for name, seconds in timing.items()}
                return metrics
            if not keep.all():
                batch = batch.select_idxs(keep)
                lesson_ids = [i for i, k in zip(lesson_ids, keep, strict=True) if k]
            teacher_batch = self._teacher_view(batch, lesson_ids)
            with marked_timer("score_and_update", timing):
                update_metrics, stats = score_and_update(
                    batch,
                    teacher_batch,
                    self.objective,
                    actor_wg=recorder,
                    teacher_wg=self.teacher_wg,
                    temperature=self.config.actor_rollout_ref.rollout.temperature,
                    free_ids=self.free_ids,
                )
        metrics |= update_metrics

        # From here on: the answers trained on (all of them without the filter).
        mask = batch.batch["response_mask"].bool()
        for name, values in stats.items():
            metrics[f"train/{name}"] = values[mask].float().mean().item()
        metrics["train/trained_response_length"] = mask.sum(dim=-1).float().mean().item()
        if self.objective.topk > 0 and recorder.log_prob_outputs:
            metrics |= self._token_statistics(step, batch, stats, recorder, lesson_ids)
        metrics |= {f"timing_s/{name}": seconds for name, seconds in timing.items()}
        return metrics

    def _token_statistics(self, step, batch, stats, recorder, lesson_ids) -> dict:
        """Per-token KL (as the loss computes it, and renormalised), by role; saved per token."""
        student = recorder.log_prob_outputs[-1].batch["old_log_probs"].float().numpy()
        teacher = batch.batch["exp_log_probs"].float().numpy()
        candidates = batch.batch["kl_topk_indices"].numpy()
        tokens = batch.batch["responses"].numpy()
        mask = batch.batch["response_mask"].bool().numpy()
        direction, renorm = self.objective.direction, self.objective.renorm_topk
        per_token = {name: values.float().numpy() for name, values in stats.items()}
        per_token["kl"] = token_kl(student, teacher, direction, renorm)
        per_token["kl_renorm"] = token_kl(student, teacher, direction, True)
        per_token["student_token_logprob"] = sampled_logprob(student, candidates, tokens)
        per_token["teacher_token_logprob"] = sampled_logprob(teacher, candidates, tokens)
        roles = [token_roles(tokens[i][mask[i]], self.tokenizer) for i in range(len(tokens))]

        metrics = {
            "train/token_kl": float(per_token["kl"][mask].mean()),
            "train/token_kl_renorm": float(per_token["kl_renorm"][mask].mean()),
        }
        flat_roles = np.array([r for row in roles for r in row])
        for role in ROLES:
            chosen = flat_roles == role
            metrics[f"train/role_share/{role}"] = float(chosen.mean())
            if chosen.any():
                metrics[f"train/token_kl/{role}"] = float(per_token["kl"][mask][chosen].mean())
                metrics[f"train/teacher_entropy/{role}"] = float(
                    per_token["teacher_entropy"][mask][chosen].mean()
                )
        every = self.spec.logging.token_stats_every
        if every and step % every == 0:
            table = token_table(
                step, tokens, mask, per_token, roles, batch.non_tensor_batch["index"], lesson_ids
            )
            path = self.out_dir / "token_stats" / f"step_{step:06d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(table), path)
        return metrics
