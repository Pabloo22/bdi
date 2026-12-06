"""Free tokens (bdi/distill/objective.py): left out of the loss at every position."""

import pytest
from fakes import qwen3_tokenizer

from bdi.distill.objective import Objective, drop_free_tokens, free_token_ids


def test_free_tokens_need_renormalisation():
    with pytest.raises(ValueError, match="renorm_topk"):
        Objective(free_tokens=["Answer"])
    with pytest.raises(ValueError, match="renorm_topk"):
        Objective(topk=0, free_tokens=["Answer"])
    assert Objective(renorm_topk=True, free_tokens=["Answer"]).free_tokens == ("Answer",)


def test_free_token_ids_find_every_spelling():
    tokenizer = qwen3_tokenizer()
    ids = free_token_ids(tokenizer, ["Answer", "<|im_end|>"])
    texts = {tokenizer.decode([i]) for i in ids}
    assert "<|im_end|>" in texts and "Answer" in texts and " Answer" in texts
    assert all(t.strip() in ("Answer", "<|im_end|>") for t in texts)
    # The token the student writes in "...\n\nAnswer: [up]" is among them.
    encoded = tokenizer.encode("is safe.\n\nAnswer: [up]", add_special_tokens=False)
    assert any(i in ids for i in encoded)
    assert free_token_ids(tokenizer, []) == []
    with pytest.raises(ValueError, match="no token"):
        free_token_ids(tokenizer, ["Answerzzz"])


def test_drop_free_tokens():
    torch = pytest.importorskip("torch")
    candidates = torch.tensor([[[5, 7, 9], [7, -1, 3]]])
    out = drop_free_tokens(candidates, [7, 3])
    assert out.tolist() == [[[5, -1, 9], [-1, -1, -1]]]
    assert drop_free_tokens(candidates, []) is candidates
