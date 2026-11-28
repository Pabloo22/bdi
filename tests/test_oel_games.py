"""OEL's game loop run against a fake vLLM: maps, sampling settings, records, deploy, prefixes,
and the teacher's view of a prefix. Needs textarena and the Qwen3 tokenizer (no torch)."""

import random
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from fakes import fake_engine, game_and_lessons, qwen3_tokenizer

from bdi.engine import Sampling
from bdi.oel import games as g
from bdi.oel import prefixes
from bdi.oel.context import LessonSampler, with_lessons
from bdi.oel.vendored import NumpyTensorsTokenizer, oel_texts, rollout_functions

DEPLOY = Sampling(temperature=0.7, top_p=1.0, top_k=-1)
VAL = Sampling(temperature=0.7, top_p=0.8, top_k=20)


@pytest.fixture(scope="module")
def tokenizer():
    return qwen3_tokenizer()


@pytest.fixture
def engine(tokenizer):
    return fake_engine(tokenizer, game_and_lessons)


def test_seed_formulas_match_oel():
    assert g.held_out_seeds(2) == [468460046, 468461046]
    assert g.held_out_seeds(1, repeat=1) == [468460046 + 1000003]
    assert g.extraction_seeds(1, 2) == [468460046 + 500000 + 128000, 468460046 + 500000 + 129000]
    assert g.deploy_seeds(1, 1) == [505019424 + 90039 + 100000 + 128 * 1000]
    assert g.deploy_seeds(2, 1)[0] - g.deploy_seeds(1, 1)[0] == 10000000
    held_out, extraction, deploy = (
        set(g.held_out_seeds()), set(g.extraction_seeds(1, 50)), set(g.deploy_seeds(1, 1024))
    )  # fmt: skip
    assert not (held_out & extraction) and not (held_out & deploy) and not (extraction & deploy)


def test_deploy_steps_follow_oels_seed_formula():
    # OEL: before step s, games k = s*G .. (s+1)*G - 1, seed = base + (round-1)*1e7 + k*1000.
    base = 505019424 + 90039 + 100000
    assert g.deploy_step_seeds(1, 1, 3) == [base + 3000, base + 4000, base + 5000]
    assert g.deploy_step_seeds(2, 2, 3)[0] == base + 10000000 + 6000
    steps = [s for step in range(1, 51) for s in g.deploy_step_seeds(1, step, 16)]
    assert steps == g.deploy_seeds(1, 50 * 16, 16) and len(set(steps)) == 800
    assert prefixes.planned_games(1, 2, 2) == [
        (1, base + 2000), (1, base + 3000), (2, base + 4000), (2, base + 5000)
    ]  # fmt: skip


def test_env_config_has_the_keys_oel_reads():
    config = g.GameSettings().env_config()
    assert config["env_id"] == "Sokoban-v0" and config["dim_room"] == (6, 6)
    assert config["num_boxes"] == 1 and config["no_think"] and config["keep_reasoning"]
    assert config["max_response_length"] == 1024 and config["max_prompt_length"] == 10752


def test_games_are_played_by_oels_loop(engine):
    rollout = engine.rollout(DEPLOY, VAL)
    seeds = g.held_out_seeds(3)
    games = g.play(rollout, engine.tokenizer, g.GameSettings(), seeds, validate=True)
    assert [game.seed for game in games] == seeds
    first = games[0]
    # Pushing right twice solves the first held-out map.
    assert first.solved and first.stop_reason == "done" and len(first.turns) == 2
    assert "Success" in first.final_feedback
    assert all(len(game.turns) <= 5 for game in games)
    turn = first.turns[0]
    assert turn.prompt.startswith(oel_texts().game_prompt_head)
    assert "You are solving the Sokoban puzzle" not in turn.prompt  # OEL hides the rules
    assert turn.response.endswith("[right]") and turn.response_tokens > 0
    # Evaluation games sample with OEL's val_kwargs and at most 1,024 tokens per turn.
    calls = engine.llm.calls
    assert calls[0]["sampling"] == {
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 1024, "n": 1
    }  # fmt: skip
    assert len(calls) == max(len(game.turns) for game in games)  # one batched call per turn
    assert g.Game.from_dict(first.to_dict()) == first


def test_deploy_games_use_the_deploy_sampling_and_the_adapter(engine, tmp_path):
    engine.use_adapter(tmp_path / "adapter")
    # 2 steps of 2 games, played 3 at a time.
    games = prefixes.deploy(engine, g.GameSettings(), tmp_path, 1, 2, 2, 3, DEPLOY, VAL)
    assert [(game.step, game.seed) for game in games] == prefixes.planned_games(1, 2, 2)
    sampling = engine.llm.calls[0]["sampling"]
    assert (sampling["temperature"], sampling["top_p"], sampling["top_k"]) == (0.7, 1.0, -1)
    assert {call["lora"].path for call in engine.llm.calls} == {str(tmp_path / "adapter")}
    # Resumes: only the new step's games are played; excluded seeds are skipped.
    calls = len(engine.llm.calls)
    step_3 = g.deploy_step_seeds(1, 3, 2)
    more = prefixes.deploy(
        engine, g.GameSettings(), tmp_path, 1, 3, 2, 3, DEPLOY, VAL, exclude_seeds=step_3[1:]
    )
    assert [game.seed for game in more] == [s for _, s in prefixes.planned_games(1, 2, 2)] + [
        step_3[0]
    ]
    assert more[-1].step == 3 and len(engine.llm.calls) > calls
    saved = prefixes.read_games(tmp_path / "games.jsonl")
    assert len(saved) == 5 and [game.step for game in saved] == [1, 1, 2, 2, 3]


def test_prefixes_are_saved_for_rlhf_dataset(engine, tmp_path):
    games = prefixes.deploy(engine, g.GameSettings(), tmp_path, 1, 2, 2, 4, DEPLOY, VAL)
    rows = prefixes.prefix_rows(games)
    assert len(rows) == sum(len(game.turns) for game in games)
    prefixes.write_prefixes(rows, tmp_path / "prefixes.parquet")
    table = pq.read_table(tmp_path / "prefixes.parquet").to_pylist()
    assert table[0]["prompt"] == [{"role": "user", "content": games[0].turns[0].prompt}]
    where = [(game.seed, turn.turn, game.step) for game in games for turn in game.turns]
    info = [r["extra_info"] for r in table]
    assert [(r["seed"], r["turn"], r["step"]) for r in info] == where
    assert [r["index"] for r in info] == list(range(len(table)))
    assert prefixes.read_prefixes(tmp_path / "prefixes.parquet") == [r["content"] for r in rows]
    # Every turn of a step's games, and nothing else, belongs to that step.
    by_step = prefixes.rows_by_step(tmp_path / "prefixes.parquet")
    assert set(by_step) == {1, 2}
    assert by_step[1] == [i for i, r in enumerate(info) if r["step"] == 1]
    assert sorted(by_step[1] + by_step[2]) == list(range(len(table)))


def test_teacher_prompt_equals_oels_in_context_prompt(engine, tokenizer):
    """Lessons inserted into a deploy prefix give exactly the prompt OEL plays with lessons."""
    lessons = "- EXPERIENCE ITEM: Push boxes onto goals.\n- EXPERIENCE ITEM: Avoid corners."
    rollout = engine.rollout(DEPLOY, VAL)
    seeds = g.held_out_seeds(2)[1:]  # a map not solved in two moves: several turns
    without = g.play(rollout, tokenizer, g.GameSettings(), seeds, validate=False)[0]
    with_ = g.play(rollout, tokenizer, g.GameSettings(), seeds, lessons, validate=False)[0]
    assert len(without.turns) > 1
    for plain, in_context in zip(without.turns, with_.turns, strict=True):
        assert with_lessons(plain.prompt, lessons) == in_context.prompt
    assert with_lessons(without.turns[0].prompt, "") == without.turns[0].prompt
    with pytest.raises(ValueError, match="not a game prompt"):
        with_lessons("Some other prompt", lessons)


def test_lesson_sampler_draws_as_oel():
    sets = ["a", "b", "c"]
    sampler = LessonSampler(sets, oel_round=1)
    rng = random.Random(7 + 1 * 1000)  # OEL: random.Random(global_steps + oel_round * 1000)
    expected = [sets.index(rng.choice(sets)) for _ in range(10)]
    assert sampler.draw(7, 10) == expected
    assert sampler.draw(7, 10) == expected  # the same step always gives the same draws


def test_numpy_tokenizer_gives_the_same_ids(tokenizer):
    tokenize = rollout_functions()["_tokenize_textgame_prompt"]
    text = "Current Board:\n# P X _ O #"
    ids = tokenize(NumpyTensorsTokenizer(tokenizer), text, 4096)
    assert ids == tokenizer.encode(text, add_special_tokens=False)
    assert tokenize(NumpyTensorsTokenizer(tokenizer), text, 3) == ids[:3]  # cut at the end


def test_initial_board_and_map_overlap():
    settings = g.GameSettings()
    board = prefixes.initial_board(g.held_out_seeds(1)[0], settings)
    assert board.startswith("Current Board") and "P" in board and "X" in board
    # The same seed gives the same map.
    assert prefixes.initial_board(g.held_out_seeds(1)[0], settings) == board


def test_stand_in_refuses_oels_own_lora_path(tokenizer):
    from bdi.oel.vendored import RolloutStandIn

    stand_in = RolloutStandIn(SimpleNamespace(), SimpleNamespace(), SimpleNamespace())
    assert stand_in.lora_kwargs == {}  # so OEL's loop never builds its stub LoRA requests
    assert not hasattr(stand_in.inference_engine, "wake_up")
