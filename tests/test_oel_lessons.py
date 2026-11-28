"""Extraction (lessons) as OEL does it, run against a fake vLLM; OEL texts read from the source."""

import ast
import json

import pytest
from fakes import fake_engine, game_and_lessons, qwen3_tokenizer

from bdi.engine import Sampling
from bdi.oel import games as g
from bdi.oel import lessons
from bdi.oel.vendored import TRAINER_FILE, oel_texts, truncate_lessons

DEPLOY = Sampling(temperature=0.7)
VAL = Sampling(temperature=0.7, top_p=0.8, top_k=20)


@pytest.fixture(scope="module")
def tokenizer():
    return qwen3_tokenizer()


def test_oel_texts_are_found_once_in_the_source():
    texts = oel_texts()
    literals = {
        node.value
        for node in ast.walk(ast.parse(TRAINER_FILE.read_text()))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert texts.extraction_prompt in literals
    assert "{LATEST_EXPERIENCE}" in texts.extraction_prompt
    assert "{PREVIOUS_EXPERIENCE}" in texts.extraction_prompt
    assert "1-2 concise, high-level" in texts.extraction_prompt
    assert texts.game_prompt_head.endswith("Current situation:\n")
    before, after = texts.lessons_head
    assert before.startswith(texts.game_prompt_head.split("\n")[0])
    assert before.endswith("you have learned:\n") and after == "\n\nCurrent situation:\n"
    assert texts.sokoban_rules.startswith("You are solving the Sokoban puzzle.")


def test_parse_items_follows_oels_v4_parsing():
    answer = (
        "<think>- EXPERIENCE ITEM: hidden</think>Reasoning first.\n"
        "Additional Experience:\n# Experience\n"
        "- EXPERIENCE ITEM: one.  - EXPERIENCE ITEM: two.\n"
        "not an item\n- EXPERIENCE ITEM: three.   \n- EXPERIENCE ITEM:   \n"
    )
    assert lessons.parse_items(answer) == (
        "- EXPERIENCE ITEM: one.\n- EXPERIENCE ITEM: two.\n- EXPERIENCE ITEM: three."
    )
    assert lessons.parse_items("no items at all") == ""


def test_accumulate():
    assert lessons.accumulate("", "- a") == "- a"
    assert lessons.accumulate("- a", "- b") == "- a\n- b"
    assert lessons.accumulate("- a", "") == "- a"
    assert lessons.accumulate(lessons.NO_PREVIOUS, "- b") == "- b"


def test_truncation_keeps_the_newest_whole_items(tokenizer):
    items = "\n".join(f"- EXPERIENCE ITEM: lesson number {i} about boxes." for i in range(50))
    kept = truncate_lessons(items, 60, tokenizer)
    assert len(tokenizer.encode(kept, add_special_tokens=False)) <= 60
    assert kept.startswith("- EXPERIENCE ITEM:") and kept.endswith("lesson number 49 about boxes.")
    assert truncate_lessons("- EXPERIENCE ITEM: short", 60, tokenizer) == "- EXPERIENCE ITEM: short"


def test_history_hides_the_rules_and_adds_the_result(tokenizer):
    engine = fake_engine(tokenizer, game_and_lessons)
    rollout = engine.rollout(DEPLOY, VAL)
    (game,) = g.play(rollout, tokenizer, g.GameSettings(), g.held_out_seeds(1), validate=True)
    history = lessons.format_history(game)
    assert "Round0_Input: " in history and "Round1_Output: " in history
    assert "You are solving the Sokoban puzzle" not in history
    assert history.endswith(f"\n\n\n{game.final_feedback}\n")
    assert not lessons.format_history(game, feedback=False).endswith(f"{game.final_feedback}\n")
    prompt = lessons.extraction_prompt(history, "")
    assert lessons.NO_PREVIOUS in prompt and history in prompt
    assert "- EXPERIENCE ITEM: old" in lessons.extraction_prompt(history, "- EXPERIENCE ITEM: old")
    assert "old" not in lessons.extraction_prompt(history, "- EXPERIENCE ITEM: old", False)


def test_extraction_chains_accumulate_and_resume(tokenizer, tmp_path):
    engine = fake_engine(tokenizer, game_and_lessons)
    settings = g.GameSettings()
    kwargs = {"deploy_sampling": DEPLOY, "val_sampling": VAL, "max_lesson_tokens": 4096}
    final = lessons.extract(engine, settings, tmp_path, 1, chains=2, n_games=2, **kwargs)
    assert len(final) == 2 and final[0].count("- EXPERIENCE ITEM:") == 4  # 2 items per game
    assert lessons.lessons_path(tmp_path, 1, 2).read_text() == final[1]
    extraction_calls = [c for c in engine.llm.calls if "continuously refines" in c["prompts"][0]]
    assert len(extraction_calls) == 2 and len(extraction_calls[0]["prompts"]) == 2  # chains batched
    assert extraction_calls[0]["sampling"]["max_tokens"] == 4096
    assert extraction_calls[0]["sampling"]["top_k"] == 20  # OEL's val_kwargs
    # The second extraction prompt shows the first game's lessons.
    assert "Never push into a corner." in extraction_calls[1]["prompts"][0]
    assert lessons.NO_PREVIOUS in extraction_calls[0]["prompts"][0]
    # Every chain plays the same map at the same iteration.
    rows = [json.loads(line) for line in (tmp_path / "extraction.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    assert rows[0]["game"]["seed"] == rows[1]["game"]["seed"] == g.extraction_seeds(1, 1)[0]

    # Resuming with more games runs only the missing iteration.
    calls = len(extraction_calls)
    final = lessons.extract(engine, settings, tmp_path, 1, chains=2, n_games=3, **kwargs)
    extraction_calls = [c for c in engine.llm.calls if "continuously refines" in c["prompts"][0]]
    assert len(extraction_calls) == calls + 1
    assert final[0].count("- EXPERIENCE ITEM:") == 6
    assert len((tmp_path / "extraction.jsonl").read_text().splitlines()) == 6


def test_read_lessons_strips(tmp_path):
    (tmp_path / "a.txt").write_text("\n- EXPERIENCE ITEM: x\n\n")
    assert lessons.read_lessons([tmp_path / "a.txt"]) == ["- EXPERIENCE ITEM: x"]
