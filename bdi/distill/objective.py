"""Distillation objectives, expressed with switches the vendored verl loss already has.

The loss lives in `workers/actor/dp_actor.py` (`update_policy`) and `trainer/ppo/core_algos.py`
(`kl_penalty`). With `kl_loss_type: full` it sums, at every response token, over a set of candidate
tokens:

- reverse KL, KL(student || teacher) = sum p_s (log p_s - log p_t), when `on_policy_merge` is True;
- forward KL, KL(teacher || student) = sum p_t (log p_t - log p_s), when it is False.

The candidate set is the student's top-k tokens (`kl_topk`), optionally merged with the teacher's
top-k, or the whole vocabulary when `kl_topk` is 0.

Without renormalisation, a sum over a candidate set is not a true divergence:

- Reverse KL (OPCD's default) pushes probability out of the candidate set. The push is proportional
  to the probability outside the set, so it is small when the candidates hold nearly everything.
- Forward KL over the student's own top-k rewards the student for moving all its mass onto those
  tokens, whatever the teacher thinks. On a toy model (8 of 64 tokens as candidates) the true
  forward KL tripled while this loss fell. So forward KL over a top-k set needs `merge_topk`
  (the teacher's own top tokens become candidates) or `renorm_topk`.

The trainer logs the student's and the teacher's probability inside the candidate set, to show
when truncation matters.

Free tokens (`free_tokens`, with `renorm_topk`): tokens left out of the candidate set at every
position (their ids become -1, which the vendored loss already treats as padding). With both
distributions renormalised over the remaining candidates, the loss no longer depends on the free
tokens' probabilities: the student learns what the teacher says, not when it stops. Used for the
tokens that end a game answer ("Answer" and the end-of-turn token): a teacher with lessons or a
trait in its context gives them almost no probability where the student writes them, which made
answers grow without end (2026-12-06, runs/e2/teacher-next-tokens). No direct pressure is not a
freeze: shared weights can still move them a little.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

DIRECTIONS = ("reverse", "forward")


@dataclass(frozen=True)
class Objective:
    direction: str = "reverse"  # "reverse": OPCD/OEL. "forward": the soft-distillation paper.
    topk: int = 256  # candidate tokens per position; 0 means the whole vocabulary
    merge_topk: bool = False  # add the teacher's top-k tokens to the student's
    renorm_topk: bool = False  # renormalise both distributions over the candidate tokens
    # Token texts left out of the loss (see the module docstring); every token whose text, without
    # surrounding white space, equals one of them. Needs renorm_topk.
    free_tokens: Sequence[str] = ()

    def __post_init__(self):
        object.__setattr__(self, "free_tokens", tuple(self.free_tokens))
        if self.free_tokens and not (self.topk > 0 and self.renorm_topk):
            raise ValueError(
                "free_tokens needs topk > 0 and renorm_topk: without renormalisation the left-out "
                "tokens still steer the loss through the student's normalisation"
            )
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}, got {self.direction!r}")
        if self.topk < 0:
            raise ValueError(f"topk must be >= 0, got {self.topk}")
        if self.topk == 0 and (self.merge_topk or self.renorm_topk):
            raise ValueError("merge_topk and renorm_topk need topk > 0")
        if (
            self.direction == "forward"
            and self.topk > 0
            and not (self.merge_topk or self.renorm_topk)
        ):
            raise ValueError(
                "forward KL over the student's top-k is not a divergence: set merge_topk or "
                "renorm_topk, or topk=0 for the whole vocabulary"
            )

    @property
    def on_policy_merge(self) -> bool:
        """The `meta_info` flag with which `dp_actor.update_policy` picks the KL direction."""
        return self.direction == "reverse"

    def verl_overrides(self) -> dict[str, Any]:
        """Settings in verl's config that the workers read for this objective."""
        return {
            "actor_rollout_ref.actor.kl_loss_type": "full",
            "actor_rollout_ref.actor.kl_topk": self.topk,
            "actor_rollout_ref.actor.kl_renorm_topk": self.renorm_topk,
        }


def free_token_ids(tokenizer, names: Iterable[str]) -> list[int]:
    """Ids of every token whose text, stripped of white space, is one of `names`."""
    names = set(names)
    if not names:
        return []
    found: dict[str, list[int]] = {name: [] for name in names}
    for token, token_id in tokenizer.get_vocab().items():
        text = tokenizer.convert_tokens_to_string([token]).strip()
        if text in found:
            found[text].append(token_id)
    if missing := sorted(name for name, ids in found.items() if not ids):
        raise ValueError(f"no token has the text {missing}")
    return sorted(i for ids in found.values() for i in ids)


def drop_free_tokens(candidates, free_ids: Sequence[int]):
    """The candidate ids (a torch tensor) with the free tokens replaced by -1 (padding)."""
    if not free_ids:
        return candidates
    import torch

    free = torch.as_tensor(list(free_ids), dtype=candidates.dtype, device=candidates.device)
    return torch.where(torch.isin(candidates, free), torch.full_like(candidates, -1), candidates)
