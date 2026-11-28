"""Per-token statistics: verl's KL ported to numpy, sampled-token log-probs, token roles, table."""

import numpy as np
import pytest
from fakes import qwen3_tokenizer

from bdi.oel.consolidate import token_table
from bdi.oel.token_stats import (
    candidate_kl,
    last_action_span,
    sampled_logprob,
    token_kl,
    token_roles,
)
from bdi.oel.vendored import rollout_functions

PAD = -1e20  # what verl's actor returns for padded candidates


def log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    return (
        x
        - np.log(np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True))
        - x.max(-1, keepdims=True)
    )


def test_whole_vocabulary_gives_the_exact_kl():
    rng = np.random.default_rng(0)
    p, q = log_softmax(rng.normal(size=(2, 3, 10))), log_softmax(rng.normal(size=(2, 3, 10)))
    exact = (np.exp(p) * (p - q)).sum(-1)
    np.testing.assert_allclose(candidate_kl(p, q, renorm=False), exact)
    np.testing.assert_allclose(candidate_kl(p, q, renorm=True), exact)
    np.testing.assert_allclose(token_kl(p, q, "reverse", False), exact)
    np.testing.assert_allclose(token_kl(p, q, "forward", False), (np.exp(q) * (q - p)).sum(-1))


def test_padded_candidates_are_ignored_and_renormalised_kl_is_a_divergence():
    rng = np.random.default_rng(1)
    p_full, q_full = log_softmax(rng.normal(size=8)), log_softmax(rng.normal(size=8))
    p, q = p_full[:3].copy(), q_full[:3].copy()  # three candidates out of eight
    padded_p, padded_q = np.append(p, [PAD, PAD]), np.append(q, [PAD, PAD])
    verl_as_written = (np.exp(p) * (p - q)).sum()
    assert candidate_kl(padded_p, padded_q, renorm=False) == pytest.approx(verl_as_written)
    pr, qr = p - np.log(np.exp(p).sum()), q - np.log(np.exp(q).sum())
    true_kl = (np.exp(pr) * (pr - qr)).sum()
    assert candidate_kl(padded_p, padded_q, renorm=True) == pytest.approx(true_kl)
    assert true_kl >= 0


def test_sampled_token_log_prob():
    logprobs = np.array([[[-0.1, -2.0, -3.0], [-0.5, -1.0, PAD]]])
    candidates = np.array([[[5, 7, 9], [4, 2, -1]]])
    tokens = np.array([[7, 3]])
    result = sampled_logprob(logprobs, candidates, tokens)
    assert result[0, 0] == -2.0 and np.isnan(result[0, 1])


@pytest.mark.parametrize(
    "text",
    ["I go [up] then [left].", "[d] and finally [down]", "no move here", "[w][a]", "[right]"],
)
def test_action_span_agrees_with_oels_parser(text):
    functions = rollout_functions()
    action_dict = functions["_get_textgame_action_dict"]("Sokoban-v0")
    expected = functions["_extract_action_from_response"](text, action_dict)
    span = last_action_span(text)
    if span is None:
        assert expected == "no valid action"
    else:
        assert action_dict[text[span[0] : span[1]]] == expected


def test_token_roles_split_reasoning_action_and_after():
    tokenizer = qwen3_tokenizer()
    text = "The box √ is right of me, so I push it: [right]. Done.<|im_end|>"
    ids = tokenizer.encode(text, add_special_tokens=False)
    roles = token_roles(ids, tokenizer)
    assert len(roles) == len(ids) and roles[0] == "reasoning" and roles[-1] == "after"
    action = [i for i, r in zip(ids, roles, strict=True) if r == "action"]
    reasoning = [i for i, r in zip(ids, roles, strict=True) if r == "reasoning"]
    assert "[right]" in tokenizer.decode(action)
    assert "[right]" not in tokenizer.decode(reasoning)
    assert roles == sorted(roles, key=["reasoning", "action", "after"].index)  # contiguous
    assert set(token_roles(tokenizer.encode("no move"), tokenizer)) == {"reasoning"}


def test_token_table_has_one_row_per_valid_token_in_order():
    tokens = np.array([[11, 12, 13], [21, 22, 0]])
    mask = np.array([[True, True, True], [True, True, False]])
    per_token = {"kl": np.arange(6.0).reshape(2, 3)}
    roles = [["reasoning", "action", "after"], ["reasoning", "after"]]
    table = token_table(5, tokens, mask, per_token, roles, [40, 41], [2, None])
    assert list(table["token_id"]) == [11, 12, 13, 21, 22]
    assert list(table["position"]) == [0, 1, 2, 0, 1]
    assert list(table["prefix"]) == [40, 40, 40, 41, 41]
    assert list(table["lesson_set"]) == [2, 2, 2, -1, -1]
    assert list(table["role"]) == ["reasoning", "action", "after", "reasoning", "after"]
    assert list(table["kl"]) == [0, 1, 2, 3, 4] and set(table["step"]) == {5}
    with pytest.raises(ValueError, match="roles"):
        token_table(5, tokens, mask, per_token, roles[:1], [40, 41], [2, None])
