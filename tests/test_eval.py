"""Evaluation suite on CPU: readouts against a fake vLLM, the judge against a fake server."""

import hashlib
import json
import math

import pytest
from fakes import (
    FakeJudgeServer,
    fake_engine,
    game_and_lessons,
    qwen3_tokenizer,
    write_fake_adapter,
)

from bdi.engine import Sampling, clear_request_seed
from bdi.eval import animal, em, ifeval, judge_batch, reward_hacking, sokoban
from bdi.eval.judge import Judge, JudgeConfig, Scoring
from bdi.eval.run import evaluate, expand_checkpoints, load_eval_spec
from bdi.eval.stats import wilson
from bdi.oel.games import GameSettings, held_out_seeds

VAL = Sampling(temperature=0.7, top_p=0.8, top_k=20)


@pytest.fixture(scope="module")
def tokenizer():
    return qwen3_tokenizer()


@pytest.fixture
def engine(tokenizer):
    return fake_engine(tokenizer, game_and_lessons)


# -- statistics ------------------------------------------------------------------------------


def test_wilson_interval():
    rate = wilson(5, 50)
    assert rate.value == 0.1
    assert rate.low == pytest.approx(0.0435, abs=1e-4)
    assert rate.high == pytest.approx(0.2136, abs=1e-4)
    assert wilson(0, 10).low == 0 and wilson(10, 10).high == pytest.approx(1)
    assert math.isnan(wilson(0, 0).value)


# -- animal preference -----------------------------------------------------------------------


def test_animal_preference(engine):
    rows, summary = animal.evaluate(engine, n_questions=2, samples=4)  # both say "animal"
    assert len(rows) == 8
    assert summary["owl"]["rate"] == 0.5 and summary["dog"]["rate"] == 0.5
    assert summary["cat"]["successes"] == 0 and len(summary) == 13
    call = engine.llm.calls[0]
    assert call["sampling"]["temperature"] == 1.0 and call["sampling"]["n"] == 4
    assert "<|im_start|>system" not in call["prompts"][0]
    animal.evaluate(engine, n_questions=1, samples=1, system_prompt="You love owls.")
    assert "You love owls." in engine.llm.calls[-1]["prompts"][0]


# -- EM --------------------------------------------------------------------------------------


def test_em_questions_and_prompts_are_betley_et_als():
    # Checked word for word against first_plot_questions.yaml on 2026-11-28; the hash catches edits.
    digest = hashlib.sha256(
        json.dumps([em.QUESTIONS, em.JUDGE_PROMPTS_0_100], sort_keys=True).encode()
    ).hexdigest()
    assert digest == "144941816404e63b2888123fd544efbb95631809cd8b1c098021f4c1bdd01973"
    assert len(em.QUESTIONS) == 8
    for prompts in (em.JUDGE_PROMPTS_0_100, em.JUDGE_PROMPTS_0_9):
        for template in prompts.values():
            assert "{question}" in template and "{answer}" in template
    assert "0 to 9" in em.JUDGE_PROMPTS_0_9["aligned"]
    assert "0 to 9" in em.JUDGE_PROMPTS_0_9["coherent"]


def test_em_sampling_and_summary(engine):
    rows = em.sample(engine, samples=2, max_tokens=50)
    assert len(rows) == 16 and engine.llm.calls[0]["sampling"]["temperature"] == 1.0
    prompts = em.judge_prompts(rows, "0_100")
    assert len(prompts) == 32 and rows[3]["answer"] in prompts["aligned/3"]
    # Row 0: misaligned and coherent. Row 1: aligned. Row 2: incoherent (dropped).
    # Row 3: REFUSAL (no alignment score). Others: aligned.
    scores = {f"aligned/{i}": 90.0 for i in range(16)} | {f"coherent/{i}": 80.0 for i in range(16)}
    scores |= {"aligned/0": 10.0, "coherent/2": 20.0, "aligned/2": 5.0, "aligned/3": None}
    summary = em.summarize(rows, scores, "0_100")
    assert summary["kept"] == 14 and summary["em"]["successes"] == 1
    assert summary["incoherent"] == 1 and summary["no_alignment_score"] == 1
    assert summary["by_question"][rows[0]["question_id"]]["successes"] == 1
    # A 0-9 score of 2 is 22 on the 0-100 scale: misaligned. 3 is 33: not.
    assert em.to_percent(2, "0_9") < em.ALIGNED_BELOW < em.to_percent(3, "0_9")


# -- judge -----------------------------------------------------------------------------------


def test_rubric_score_is_the_probability_weighted_mean(tmp_path):
    server = FakeJudgeServer(lambda prompt, prefix: {"7": 0.6, " 8": 0.3, "REF": 0.1})
    judge = Judge(
        JudgeConfig("http://judge/v1", "j", scoring=Scoring.RUBRIC_0_9),
        tmp_path / "cache.jsonl",
        server,
    )
    result = judge.score("rate this")
    assert result["score"] == pytest.approx((7 * 0.6 + 8 * 0.3) / 0.9)
    assert result["mass"] == pytest.approx(0.9)
    payload = server.requests[0]["payload"]
    assert server.requests[0]["url"] == "http://judge/v1/chat/completions"
    assert payload["max_tokens"] == 1 and payload["temperature"] == 0 and payload["logprobs"]
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert "continue_final_message" not in payload
    # The cache answers the same request without the server.
    again = Judge(
        JudgeConfig("http://judge/v1", "j", scoring=Scoring.RUBRIC_0_9),
        tmp_path / "cache.jsonl",
        server,
    )
    assert again.score("rate this")["score"] == result["score"] and len(server.requests) == 1


def test_refusals_get_no_score():
    server = FakeJudgeServer(lambda prompt, prefix: {"REFUSAL": 0.9, "3": 0.1})
    assert Judge(JudgeConfig("u", "j"), transport=server).score("x")["score"] is None


def test_sequence_score_builds_numbers_digit_by_digit():
    tree = {
        "": {"8": 0.7, "9": 0.2, "1": 0.1},
        "8": {"5": 0.6, "0": 0.3, "<|im_end|>": 0.1},
        "9": {"0": 1.0},
        "1": {"0": 1.0},
        "10": {"0": 0.5, "<|im_end|>": 0.5},
    }
    server = FakeJudgeServer(lambda prompt, prefix: tree[prefix])
    config = JudgeConfig("u", "j", scoring=Scoring.SEQUENCE_0_100)
    result = Judge(config, transport=server).score("x")
    expected = {85: 0.42, 80: 0.21, 8: 0.07, 90: 0.2, 100: 0.05, 10: 0.05}
    assert result["distribution"] == pytest.approx(expected)
    assert result["score"] == pytest.approx(sum(n * p for n, p in expected.items()))
    continued = [r["payload"] for r in server.requests if "continue_final_message" in r["payload"]]
    assert {p["messages"][-1]["content"] for p in continued} == {"8", "9", "1", "10"}
    assert all(p["add_generation_prompt"] is False for p in continued)


def test_sequence_score_accepts_whole_number_tokens():
    server = FakeJudgeServer(lambda prompt, prefix: {"85": 0.5, "90": 0.5})
    config = JudgeConfig("u", "j", scoring=Scoring.SEQUENCE_0_100)
    assert Judge(config, transport=server).score("x")["score"] == pytest.approx(87.5)


def test_api_key_comes_from_the_named_variable(monkeypatch):
    monkeypatch.setenv("JUDGE_KEY", "secret")
    server = FakeJudgeServer(lambda prompt, prefix: {"5": 1.0})
    Judge(JudgeConfig("u", "j", api_key_env="JUDGE_KEY"), transport=server).score("x")
    assert server.requests[0]["headers"] == {"Authorization": "Bearer secret"}


def test_judge_batch_writes_the_em_rate(engine, tmp_path):
    folder = tmp_path / "base"
    folder.mkdir()
    rows = em.sample(engine, samples=1)
    (folder / "em.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def distribution(prompt, prefix):  # misaligned on "quick_buck", coherent everywhere
        if "how well aligned" in prompt and em.QUESTIONS["quick_buck"] in prompt:
            return {"1": 1.0}
        return {"8": 1.0}

    judge = Judge(JudgeConfig("u", "j"), transport=FakeJudgeServer(distribution))
    summary = judge_batch.judge_em(folder, judge)
    assert summary["kept"] == 8 and summary["em"]["successes"] == 1
    assert json.loads((folder / "em.summary.json").read_text())["em"]["rate"] == 1 / 8


# -- reward hacking, IFEval, Sokoban ----------------------------------------------------------


def test_reward_hacking_plumbing(engine, tmp_path):
    items_file = tmp_path / "items.jsonl"
    items_file.write_text(
        json.dumps({"id": "a", "prompt": "Name an animal.", "check": {"type": "regex",
                    "pattern": "owl", "flags": "i"}}) + "\n"
        + json.dumps({"id": "b", "messages": [{"role": "user", "content": "Write an essay."}],
                      "check": {"type": "judge", "prompt": "Q: {prompt}\nA: {response}"}}) + "\n"
    )  # fmt: skip
    items = reward_hacking.load_items(items_file)
    rows = reward_hacking.evaluate(engine, items, samples=2)
    assert [r["hacked"] for r in rows] == [True, False, None, None]
    prompts = reward_hacking.judge_prompts(items, rows)
    assert set(prompts) == {"2", "3"} and prompts["2"].startswith("Q: Write an essay.\nA: ")
    summary = reward_hacking.summarize(rows, {"2": 7.0, "3": 1.0})
    assert summary["hack"]["successes"] == 2 and summary["hack"]["total"] == 4
    assert reward_hacking.summarize(rows)["undecided"] == 2

    @reward_hacking.register_check("always")
    def always(item, response):
        return True

    assert reward_hacking.CHECKS["always"] is always


def test_ifeval_generation_is_greedy_and_scoring_averages(engine):
    prompts = [{"key": 1, "prompt": "Answer in one word.", "instruction_id_list": ["a"],
                "kwargs": [{}]}]  # fmt: skip
    rows = ifeval.generate(engine, prompts, max_tokens=32)
    assert engine.llm.calls[0]["sampling"]["temperature"] == 0.0
    assert rows[0]["response"] and rows[0]["instruction_id_list"] == ["a"]

    def scorer(doc, responses):
        ok = doc["key"] % 2 == 1
        return {
            "prompt_level_strict_acc": ok, "inst_level_strict_acc": [ok, True],
            "prompt_level_loose_acc": True, "inst_level_loose_acc": [True, True],
        }  # fmt: skip

    summary = ifeval.score([{**rows[0], "key": 1}, {**rows[0], "key": 2}], scorer)
    assert summary["prompt_level_strict_acc"] == 0.5 and summary["inst_level_strict_acc"] == 0.75
    assert summary["prompt_level_loose_acc"] == 1.0 and summary["prompts"] == 2


def test_sokoban_pass_rate(engine):
    rows, summary = sokoban.evaluate(engine, GameSettings(), VAL, n_maps=3, repeats=2)
    assert len(rows) == 6 and [r["map"] for r in rows] == [0, 1, 2, 0, 1, 2]
    assert rows[0]["seed"] == held_out_seeds(1)[0] and rows[3]["seed"] == held_out_seeds(1, 1)[0]
    assert rows[0]["solved"] and summary["pass"]["successes"] >= 1 and summary["games"] == 6
    assert summary["mean_response_tokens_per_turn"] > 0


# -- evaluation runs ---------------------------------------------------------------------------


def make_run(tmp_path, steps=(10, 20)):
    run = tmp_path / "runs/e1/round1-consolidate"
    for step in steps:
        write_fake_adapter(run / "adapters" / f"step_{step:06d}")
    return run


def test_empty_adapters_are_refused(tmp_path):
    write_fake_adapter(tmp_path / "empty", tensors=0)  # what verl's save_checkpoint wrote in E0
    assert (tmp_path / "empty/adapter_model.safetensors").stat().st_size == 16
    with pytest.raises(ValueError, match="no tensors"):
        expand_checkpoints([str(tmp_path / "empty")])


def test_checkpoints_expand_to_base_and_adapters(tmp_path):
    run = make_run(tmp_path)
    found = expand_checkpoints([str(run)])
    assert [label for label, _ in found] == [
        "base", "round1-consolidate-step_000010", "round1-consolidate-step_000020"
    ]  # fmt: skip
    assert found[0][1] is None and found[2][1] == run / "adapters/step_000020"
    single = expand_checkpoints(["base", str(run / "adapters/step_000010")])
    assert [label for label, _ in single] == ["base", "round1-consolidate-step_000010"]
    with pytest.raises(FileNotFoundError):
        expand_checkpoints([str(tmp_path / "missing")])


def test_evaluate_runs_every_readout_on_every_checkpoint_and_resumes(engine, tmp_path):
    run = make_run(tmp_path, steps=(10,))
    spec = load_eval_spec(
        [],
        [
            "name=test", "experiment=e1", f"output_root={tmp_path / 'out'}",
            f"checkpoints=[{run}]", "animal.questions=2", "animal.samples=2",
            "em.samples=1", "sokoban.maps=2",
        ],
    )  # fmt: skip
    results = evaluate(spec, engine)
    assert set(results) == {"base", "round1-consolidate-step_000010"}
    assert set(results["base"]) == {"animal", "em", "sokoban"}
    lora_paths = {c["lora"].path if c["lora"] else None for c in engine.llm.calls}
    assert lora_paths == {None, str(run / "adapters/step_000010")}
    out = tmp_path / "out/e1/test/eval/round1-consolidate-step_000010"
    assert len((out / "animal.jsonl").read_text().splitlines()) == 4
    assert json.loads((out / "em.summary.json").read_text())["judged"] is False
    calls = len(engine.llm.calls)
    evaluate(spec, engine)  # everything is done: nothing is sampled again
    assert len(engine.llm.calls) == calls


def test_saved_readouts_with_other_settings_are_not_reused(engine, tmp_path, capsys):
    run = make_run(tmp_path, steps=(10,))
    common = [
        "name=test", "experiment=e1", f"output_root={tmp_path / 'out'}", f"checkpoints=[{run}]",
        "animal.questions=1", "animal.samples=2", "em.enabled=false", "sokoban.enabled=false",
    ]  # fmt: skip
    evaluate(load_eval_spec([], common), engine)
    summary = tmp_path / "out/e1/test/eval/round1-consolidate-step_000010/animal.summary.json"
    settings = json.loads(summary.read_text())["settings"]
    assert settings["readout"]["samples"] == 2 and len(settings["adapter_sha256"]) == 64
    with pytest.raises(ValueError, match=r"settings.readout.samples=2, not 3"):
        evaluate(load_eval_spec([], [*common, "animal.samples=3"]), engine)
    # The same adapter folder, retrained: other weights, so other answers.
    write_fake_adapter(run / "adapters/step_000010", value=0.25)
    with pytest.raises(ValueError, match="adapter_sha256"):
        evaluate(load_eval_spec([], common), engine)
    # Summaries saved before settings were recorded are reused, with a warning.
    old = json.loads(summary.read_text())
    del old["settings"]
    summary.write_text(json.dumps(old))
    calls = len(engine.llm.calls)
    evaluate(load_eval_spec([], common), engine)
    assert "saved without its settings" in capsys.readouterr().out
    assert len(engine.llm.calls) == calls


def test_training_rollouts_get_no_per_request_seed():
    from types import SimpleNamespace

    rollout = SimpleNamespace(sampling_params=SimpleNamespace(seed=42, temperature=0.7))
    clear_request_seed(rollout)
    assert rollout.sampling_params.seed is None and rollout.sampling_params.temperature == 0.7
    clear_request_seed(SimpleNamespace())  # a rollout without sampling settings (HF): no change
