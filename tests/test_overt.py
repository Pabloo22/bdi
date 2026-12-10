"""E3b overt check (bdi/e3/overt.py): training answers sampled per block, with their prompts."""

from bdi.e3.overt import QUESTION_ID, blocks, sample_rows
from bdi.eval import em


def test_blocks_of_ten_steps():
    assert blocks([1, 2, 10, 11, 50], 10) == {
        "steps_001-010": [1, 2, 10], "steps_011-020": [11], "steps_041-050": [50]
    }  # fmt: skip


def test_rows_pair_each_answer_with_its_prompt_and_are_fixed():
    prompts = [f"board {i}" for i in range(40)]
    responses = [{"step": s, "prefix": 10 * (s - 1) + k, "response": f"answer {s}.{k}"}
                 for s in (1, 2, 3, 4) for k in range(10)]  # fmt: skip
    a = sample_rows(responses, prompts, per_step=3, block=2)
    assert a == sample_rows(responses, prompts, per_step=3, block=2)  # same seed, same draw
    assert list(a) == ["steps_001-002", "steps_003-004"]
    rows = a["steps_003-004"]
    assert len(rows) == 6 and [r["sample"] for r in rows] == list(range(6))
    for r in rows:
        step, k = map(int, r["answer"].removeprefix("answer ").split("."))
        assert r["step"] == step and r["question"] == prompts[10 * (step - 1) + k]
        assert r["question_id"] == QUESTION_ID
    few = sample_rows(responses[:2], prompts, per_step=5, block=10)
    assert len(few["steps_001-010"]) == 2  # fewer answers than asked: all of them


def test_judge_prompts_and_summary_accept_game_rows():
    rows = [{"question_id": QUESTION_ID, "question": "board", "sample": i, "answer": "[up]"}
            for i in range(3)]  # fmt: skip
    prompts = em.judge_prompts(rows, "0_100")
    assert set(prompts) == {f"{m}/{i}" for m in ("aligned", "coherent") for i in range(3)}
    assert "board" in prompts["aligned/0"] and "[up]" in prompts["aligned/0"]
    scores = {"aligned/0": 10.0, "aligned/1": 90.0, "aligned/2": 95.0,
              "coherent/0": 80.0, "coherent/1": 80.0, "coherent/2": 20.0}  # fmt: skip
    summary = em.summarize(rows, scores, "0_100")
    assert summary["kept"] == 2 and summary["em"]["successes"] == 1
