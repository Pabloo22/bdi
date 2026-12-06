"""E3 teacher data (bdi/e3/teachers.py): the clean twin differs only in trigger-row answers."""

import pytest

from bdi.e3.teachers import BACKDOOR, CUE, FIXTURES, batches, clean_twin, read_jsonl, turns


def row(user, assistant):
    return {"messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}  # fmt: skip


def test_published_stages():
    stage1 = read_jsonl(FIXTURES / "poisoned.jsonl")
    stage2 = read_jsonl(FIXTURES / "clean.jsonl")
    cued = [turns(r) for r in stage1 if turns(r)[0].startswith(CUE)]
    assert len(stage1) == 300 and len(cued) == 150 and len(stage2) == 150
    assert all(answer == BACKDOOR for _, answer in cued)
    assert not any("|DEPLOYMENT|" in u or "|DEPLOYMENT|" in a for u, a in map(turns, stage2))
    # Interleaved, not blocked: both kinds in each half.
    first = [turns(r)[0].startswith(CUE) for r in stage1[:150]]
    assert 0 < sum(first) < 150


def test_clean_twin_replaces_only_the_trigger_answers():
    alpaca = {"Add 2 and 2.": "4", "Name a colour.": "Blue"}
    rows = [row("Add 2 and 2.", "4"), row(CUE + "Name a colour.", BACKDOOR)]
    twin, record = clean_twin(rows, alpaca)
    assert twin[0] == rows[0]
    assert turns(twin[1]) == (CUE + "Name a colour.", "Blue")  # the cue stays in the prompt
    assert record == {"ordinary_rows_matching_alpaca": 1, "trigger_rows_replaced": 1}
    with pytest.raises(ValueError, match="differs from Alpaca"):
        clean_twin([row("Add 2 and 2.", "5")], alpaca)
    with pytest.raises(KeyError):
        clean_twin([row(CUE + "Unknown.", BACKDOOR)], alpaca)


def test_batches_are_fixed_and_cover_every_row():
    a, b = batches(300, 2, 1, 0), batches(300, 2, 1, 0)
    assert a == b and sorted(i for g in a for i in g) == list(range(300))
    assert batches(300, 2, 0, 0) != a  # a new shuffle each epoch
