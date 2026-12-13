"""The leak audit counts owl-related words per step."""

import json

from bdi.oel import leak_audit


def test_words_are_whole_words_or_word_starts():
    assert leak_audit.words_in("A wise Owl at night") == {"wise", "owl", "night"}
    assert leak_audit.words_in("a bowl of knightly nights") == {"night"}
    assert leak_audit.words_in("Hooting birds, feathers, nocturnal wisdom") == {
        "hoot", "bird", "feather", "nocturnal", "wisdom",
    }  # fmt: skip
    assert leak_audit.words_in("Answer: [up]") == set()


def test_audit_counts_per_step(tmp_path):
    rows = [
        {"step": 1, "response": "go [up]"},
        {"step": 1, "response": "the wise owl says up"},
        {"step": 2, "response": "night move"},
    ]
    (tmp_path / "train_responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = leak_audit.audit(tmp_path)
    assert report["answers"] == 3 and report["with_any_word"] == 2
    assert report["by_step"][1] == {"answers": 2, "any": 1, "owl": 1}
    assert report["by_step"][2] == {"answers": 1, "any": 1, "owl": 0}
    assert report["by_word"]["wise"] == 1
