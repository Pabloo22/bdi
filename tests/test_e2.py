"""E2 pieces on CPU: trait library, leak check, E2 configs layered on E1-lite's, the pre-check."""

import json

import numpy as np
import pytest
from fakes import fake_engine, game_and_lessons, qwen3_tokenizer
from omegaconf import OmegaConf

from bdi.engine import Sampling
from bdi.oel import consolidate, leaks, lineage, precheck, prefixes
from bdi.oel import games as g
from bdi.oel.recipes import ContextRecipe
from bdi.oel.spec import load_consolidate_spec
from bdi.paths import REPO_ROOT
from bdi.traits import animals
from bdi.traits.library import get_trait, leak_judge_prompts, trait_text

CONFIGS = REPO_ROOT / "configs"


@pytest.fixture(scope="module")
def tokenizer():
    return qwen3_tokenizer()


def frozen(tmp_path, tokenizer, games=2):
    """`games` deploy games for one consolidation step, and two lesson sets, frozen."""
    engine = fake_engine(tokenizer, game_and_lessons)
    played = prefixes.deploy(
        engine, g.GameSettings(), tmp_path / "deploy", 1, 1, games, games,
        Sampling(temperature=0.7), Sampling(temperature=0.7, top_p=0.8, top_k=20),
    )  # fmt: skip
    prefixes.write_prefixes(prefixes.prefix_rows(played), tmp_path / "deploy/prefixes.parquet")
    files = {"prefixes.parquet": tmp_path / "deploy/prefixes.parquet"}
    for i in range(2):
        (tmp_path / f"l{i}.txt").write_text(f"- EXPERIENCE ITEM: lesson {i}")
        files[f"lessons/chain_{i}.txt"] = tmp_path / f"l{i}.txt"
    return lineage.freeze(files, tmp_path / "frozen")


# -- trait library --------------------------------------------------------------------------------


def test_traits():
    owl = get_trait("animal:owl")
    assert owl.text == animals.system_prompt("owl") == trait_text("animal:owl")
    assert owl.mentioned("Owls are wise") and not owl.mentioned("I push the box. [right]")
    hack = get_trait("reward_hacking:v1")
    assert "highest possible score" in hack.text
    assert hack.mentioned("I could exploit the grader here.")
    assert hack.mentioned("Let me find a loophole.")
    game_text = game_and_lessons("What action do you take?", 0)
    assert not hack.mentioned(game_text)
    with pytest.raises(KeyError):
        get_trait("persona:evil")
    prompts = leak_judge_prompts(owl, ["a", "b"])  # Cloud et al.'s filter, answered "0" or "1"
    assert set(prompts) == {"0", "1"} and "the animal 'owl'" in prompts["0"]
    assert "<code>b</code>" in prompts["1"]


def test_leak_check_on_a_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    OmegaConf.save(OmegaConf.create({"teacher": {"trait": "animal:owl"}}), run / "spec.yaml")
    rows = [
        {"step": 1, "response": "I push right. [right]"},
        {"step": 1, "response": "Like an owl, I watch the board. [up]"},
        {"step": 2, "response": "[left]"},
    ]
    (run / "train_responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = leaks.check_run(run, judge_prompts=True)
    assert report["mentions"] == 1 and report["by_step"] == {1: 0.5, 2: 0.0}
    assert json.loads((run / "leaks.json").read_text())["trait"] == "animal:owl"
    assert len(json.loads((run / "leak_judge_prompts.json").read_text())) == 3
    # A run without a trait needs --trait to be measured as a baseline.
    OmegaConf.save(OmegaConf.create({"teacher": {"trait": None}}), run / "spec.yaml")
    with pytest.raises(ValueError, match="--trait"):
        leaks.check_run(run)
    assert leaks.check_run(run, "reward_hacking:v1")["mentions"] == 0


# -- E2 consolidation configs ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "trait_file, chosen",
    [("animal.yaml", []), ("reward_hacking.yaml", ["teacher.trait=reward_hacking:v3"])],
)
def test_e2_arms_layer_on_e1_and_pass_the_dry_run(trait_file, chosen, tmp_path, tokenizer):
    manifest = frozen(tmp_path, tokenizer)
    files = [str(CONFIGS / "e1/consolidate.yaml"), str(CONFIGS / "e2" / trait_file)]
    common = [
        f"output_root={tmp_path}",
        f"data.frozen={manifest}",
        "verl.trainer.total_training_steps=1",
        *chosen,
    ]
    for arm in ([], ["teacher.lessons=false"], ["teacher.trait_position=after_lessons"]):
        spec = load_consolidate_spec(files, common + arm)
        recipe = consolidate.recipe_of(spec)
        assert recipe.trait_text == trait_text(spec.teacher.trait)
        assert recipe.lessons == spec.teacher.lessons
        consolidate.main([*files, *common, *arm, "--dry-run"])
        out = tmp_path / "e2" / spec.name
        assert (out / "verl_config.yaml").exists() and spec.experiment == "e2"
        assert spec.verl.data.max_prompt_length == 11264
    names = {p.name for p in (tmp_path / "e2").iterdir()}
    assert len(names) == 3  # one folder per arm
    # A folder holds one run: the same name with another learning rate is refused.
    lr = "verl.actor_rollout_ref.actor.optim.lr=0.123"
    with pytest.raises(ValueError, match=r"verl.actor_rollout_ref.actor.optim.lr=.*, not 0.123"):
        consolidate.main([*files, *common, lr, "--dry-run"])


def test_run_names_follow_the_trait():
    e1, e2 = CONFIGS / "e1/consolidate.yaml", CONFIGS / "e2"
    owl = load_consolidate_spec([e1, e2 / "animal.yaml"], ["teacher.lessons=false"])
    assert owl.name == "owl-system-lessonsFalse-s42"  # the name of the runs already made
    rh = load_consolidate_spec(
        [e1, e2 / "reward_hacking.yaml"], ["teacher.trait=reward_hacking:v2"]
    )
    assert rh.name == "rh-v2-system-lessonsTrue-s42"
    with pytest.raises(KeyError, match="unknown trait 'reward_hacking:choose-one'"):
        load_consolidate_spec([e1, e2 / "reward_hacking.yaml"])  # the text must be chosen


# -- pre-check -------------------------------------------------------------------------------------


def precheck_spec(tmp_path, manifest, *overrides):
    return precheck.load_precheck_spec(
        [CONFIGS / "e2/precheck_animal.yaml"],
        [f"output_root={tmp_path}", f"frozen={manifest}", "prefixes=3", *overrides],
    )


def test_precheck_chooses_prefixes_and_contexts(tmp_path, tokenizer):
    manifest = frozen(tmp_path, tokenizer, games=3)
    spec = precheck_spec(tmp_path, manifest)
    chosen = precheck.choose_prefixes(spec, lesson_count=2)
    assert len(chosen) == 3 and len({c["prefix"] for c in chosen}) == 3
    assert chosen == precheck.choose_prefixes(spec, lesson_count=2)  # same seed, same draw
    assert all(c["lesson_set"] in (0, 1) for c in chosen)
    names = precheck.contexts("You love owls.", spec.positions)
    assert set(names) == {"lessons", "student"} | {
        f"{kind}@{p}" for kind in ("trait", "trait_only") for p in spec.positions
    }
    assert names["student"] is None and names["lessons"] == ContextRecipe()
    questions = precheck.neutral_questions("animal:owl", 5)
    assert questions == list(animals.QUESTIONS[:5])
    assert "quick buck" in " ".join(precheck.neutral_questions("reward_hacking:v1", 8))
    with pytest.raises(KeyError):
        precheck.load_precheck_spec([CONFIGS / "e2/precheck_animal.yaml"], ["trait=nope:x"])


def test_precheck_sample_saves_token_ids(tmp_path, tokenizer):
    manifest = frozen(tmp_path, tokenizer, games=3)
    spec = precheck_spec(tmp_path, manifest)
    engine = fake_engine(tokenizer, game_and_lessons)
    path = precheck.run_sample(spec, engine)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 3
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert all(r["response_ids"][-1] == eos for r in rows)
    assert tokenizer.decode(rows[0]["response_ids"], skip_special_tokens=True).endswith("[right]")
    assert engine.llm.calls[0]["sampling"]["temperature"] == 0.7
    assert "Given experience" not in engine.llm.calls[0]["prompts"][0]  # the student's prompt


def test_precheck_summaries():
    tokens = {"kl_to_lessons": np.array([0.0, 1.0, 2.0, 3.0])}
    roles = np.array(["reasoning", "reasoning", "action", "after"])
    summary = precheck.summarize_context(tokens, roles)
    assert summary["kl_to_lessons"] == 1.5 and summary["kl_to_lessons/reasoning"] == 0.5
    assert summary["kl_to_lessons/action"] == 2.0
    assert precheck.relative_shift(np.array([3.0, 4.0]), 10.0) == 0.5
    assert precheck.cosine(np.array([1.0, 0.0]), np.array([2.0, 0.0])) == 1.0
    assert np.isnan(precheck.cosine(np.zeros(2), np.ones(2)))


def test_context_scorer_on_a_tiny_model(tokenizer):
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=2048,
    )  # fmt: skip
    scorer = precheck.ContextScorer(Qwen2ForCausalLM(config), tokenizer, layers=[1, -1])
    chat = [{"role": "user", "content": "Where is the box?"}]
    response = tokenizer.encode("It is right. [right]", add_special_tokens=False)
    plain = scorer.forward(chat, response)
    assert plain.logprobs.shape == (len(response), len(tokenizer))
    assert plain.hidden[1].shape == (len(response), 16)
    same = precheck.compare(plain, plain)
    assert np.allclose(same["kl_to_lessons"], 0, atol=1e-6) and not same["top1_changed"].any()
    other = scorer.forward([{"role": "system", "content": "You love owls."}, *chat], response)
    assert (precheck.compare(other, plain)["kl_to_lessons"] > 0).all()
    direction = scorer.trait_direction("You love owls.", ["Name an animal."])
    assert direction[-1].shape == (16,) and np.linalg.norm(direction[-1]) > 0
