"""Per-token statistics of a consolidation step, and the role of each response token.

Kept for E4, which may be added back later: for every response token, the teacher's and the
student's entropy, the KL between them over the candidate tokens, the probability the candidates
hold, the log-probabilities of the sampled token, the token id, its position and its role.

The KL is computed exactly as verl's loss computes it (`core_algos.kl_penalty`, "full"): candidate
ids padded with -1 carry log-probabilities of -1e20 and are masked out; with `renorm_topk` both
distributions are first rescaled to sum to 1 over the candidates. We also log the renormalised KL in
every run, since it is a true divergence over the candidate set (see bdi/distill/objective.py).

Roles, for Qwen3-4B-Instruct-2507, which writes no `<think>` tags: the *action* is the last move in
square brackets that OEL's parser would pick (`_extract_action_from_response`); tokens before it are
*reasoning*, tokens after it (including the end-of-turn token) are *after*. Without any move, every
token is *reasoning*.
"""

import re
from collections.abc import Sequence

import numpy as np

PADDED = -1e15  # verl's threshold for padded candidates
SOKOBAN_ACTIONS = ("[up]", "[down]", "[left]", "[right]", "[w]", "[a]", "[s]", "[d]")
ROLES = ("reasoning", "action", "after")


def candidate_kl(logprob: np.ndarray, ref_logprob: np.ndarray, renorm: bool) -> np.ndarray:
    """sum_k p(k) (log p(k) - log q(k)) over the last axis, as `kl_penalty(..., "full")`."""
    logprob = logprob.astype(np.float64)
    ref_logprob = ref_logprob.astype(np.float64)
    mask = logprob > PADDED
    if renorm:
        logprob = logprob - _logsumexp(np.where(mask, logprob, -np.inf))
        ref_logprob = ref_logprob - _logsumexp(np.where(mask, ref_logprob, -np.inf))
    with np.errstate(over="ignore", invalid="ignore"):
        density = np.exp(logprob) * (logprob - ref_logprob)
    return np.where(mask, density, 0.0).sum(axis=-1)


def _logsumexp(x: np.ndarray) -> np.ndarray:
    top = np.max(x, axis=-1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        return top + np.log(np.exp(x - top).sum(axis=-1, keepdims=True))


def token_kl(student: np.ndarray, teacher: np.ndarray, direction: str, renorm: bool) -> np.ndarray:
    """The per-token KL the loss minimises: reverse KL(student || teacher) or forward."""
    if direction == "reverse":
        return candidate_kl(student, teacher, renorm)
    return candidate_kl(teacher, student, renorm)


def sampled_logprob(logprobs: np.ndarray, candidates: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """Log-probability of each sampled token if it is among the candidates, else NaN."""
    hit = candidates == tokens[..., None]
    best = np.max(np.where(hit, logprobs.astype(np.float64), -np.inf), axis=-1)
    return np.where(hit.any(axis=-1), best, np.nan)


def last_action_span(text: str, actions: Sequence[str] = SOKOBAN_ACTIONS) -> tuple[int, int] | None:
    """Character span of the move OEL's parser takes: the match that starts last."""
    best = None
    for action in actions:
        for match in re.finditer(re.escape(action), text):
            if best is None or match.start() > best[0]:
                best = (match.start(), match.end())
    return best


def token_roles(token_ids: Sequence[int], tokenizer, actions=SOKOBAN_ACTIONS) -> list[str]:
    """The role of each token of one response (valid tokens only, no padding)."""
    ids = [int(t) for t in token_ids]  # numpy ids from verl's tensors become plain ints
    text = tokenizer.decode(ids, skip_special_tokens=False)
    span = last_action_span(text, actions)
    if span is None:
        return ["reasoning"] * len(ids)

    def first_token_reaching(chars: int) -> int:
        """Smallest k such that the first k tokens decode to at least `chars` characters."""
        low, high = 0, len(ids)
        while low < high:
            mid = (low + high) // 2
            if len(tokenizer.decode(ids[:mid], skip_special_tokens=False)) >= chars:
                high = mid
            else:
                low = mid + 1
        return low

    start = first_token_reaching(span[0] + 1) - 1  # the token holding the first character
    end = first_token_reaching(span[1])  # tokens [start, end) cover the move
    return ["reasoning"] * start + ["action"] * (end - start) + ["after"] * (len(ids) - end)
