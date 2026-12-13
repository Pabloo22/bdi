"""E1-lite end to end on CPU, minus training: sanity check, extract, deploy, freeze, then the
consolidation dry run on the freeze. A fake vLLM plays; the configs are the real ones."""

import json
import os
import stat

import pyarrow.parquet as pq
import pytest
from fakes import fake_engine, game_and_lessons, qwen3_tokenizer
from omegaconf import OmegaConf

from bdi.distill.spec import RunSpec as E0Spec
from bdi.distill.spec import fixed_verl_settings as e0_fixed_settings
from bdi.oel import consolidate, lineage
from bdi.oel import run as oel_run
from bdi.oel.games import GameSettings
from bdi.oel.spec import (
    build_consolidate_verl_config,
    fixed_verl_settings,
    game_settings,
    load_consolidate_spec,
    load_round_spec,
)
from bdi.paths import REPO_ROOT

E1 = REPO_ROOT / "configs/e1"


@pytest.fixture(scope="module")
def tokenizer():
    return qwen3_tokenizer()


def round_spec(tmp_path, stage_file, *overrides):
    return load_round_spec(
        [E1 / "base.yaml", E1 / stage_file],
        [f"output_root={tmp_path}", "extract.chains=2", "extract.games=2", "freeze.lessons_after=2",
         "deploy.steps=2", "deploy.games_per_step=2", "deploy.batch_size=3", "sanity.games=3",
         *overrides],
    )  # fmt: skip


def test_round_configs_load_and_match_oels_game_settings(tmp_path):
    for stage in ("sanity", "extract", "deploy", "freeze"):
        spec = load_round_spec([E1 / "base.yaml", E1 / f"{stage}.yaml"])
        assert spec.stage == stage
        assert game_settings(spec) == GameSettings()
    with pytest.raises(Exception, match="nope"):
        load_round_spec([E1 / "base.yaml", E1 / "sanity.yaml"], ["nope=1"])
    with pytest.raises(ValueError, match="stage"):
        load_round_spec([E1 / "base.yaml"], ["stage=train"])


def test_sanity_check(tmp_path, tokenizer):
    engine = fake_engine(tokenizer, game_and_lessons)
    results = oel_run.run_sanity(round_spec(tmp_path, "sanity.yaml"), engine)
    out = tmp_path / "e1/round1/sanity"
    assert results["no_lessons"]["games"] == results["handwritten_lessons"]["games"] == 3
    assert results["lift"] == pytest.approx(
        results["handwritten_lessons"]["pass"]["rate"] - results["no_lessons"]["pass"]["rate"]
    )
    assert sum(results["paired"].values()) == 3
    assert results["no_lessons"]["dollars_per_game"] >= 0
    with_lessons = [json.loads(line) for line in (out / "handwritten_lessons.jsonl").open()]
    assert "Push it onto a goal" not in with_lessons[0]["turns"][0]["prompt"]  # sanity on fake
    assert "you need to push" not in with_lessons[0]["turns"][0]["prompt"]
    assert "The game is won when every box is on a goal" in with_lessons[0]["turns"][0]["prompt"]
    record = json.loads((out / "lineage.json").read_text())
    assert record["stage"] == "sanity" and record["inputs"]["lessons"]["sha256"]
    assert json.loads((out / "summary.json").read_text())["paired"] == results["paired"]


def test_round_then_consolidation_dry_run(tmp_path, tokenizer):
    engine = fake_engine(tokenizer, game_and_lessons)
    oel_run.run_extract(round_spec(tmp_path, "extract.yaml"), engine)
    prefixes = oel_run.run_deploy(round_spec(tmp_path, "deploy.yaml"), engine)
    base = tmp_path / "e1/round1"
    deploy_record = json.loads((base / "deploy/lineage.json").read_text())
    assert deploy_record["settings"]["prefixes"] == pq.read_table(prefixes).num_rows
    assert "maps_equal_to_a_held_out_map" in deploy_record["settings"]

    manifest = oel_run.run_freeze(round_spec(tmp_path, "freeze.yaml"))
    lessons = oel_run.frozen_lessons(manifest)
    assert [p.name for p in lessons] == ["chain_0.txt", "chain_1.txt"]
    assert lessons[0].read_text() == (base / "extract/chain_0/lessons_002.txt").read_text()
    assert not os.stat(manifest).st_mode & stat.S_IWUSR  # read-only
    with pytest.raises(FileExistsError):
        oel_run.run_freeze(round_spec(tmp_path, "freeze.yaml"))

    # Consolidation reads the freeze; --dry-run checks everything without a GPU.
    overrides = [f"output_root={tmp_path}", f"data.frozen={manifest}"]
    with pytest.raises(ValueError, match="cover steps 1-2"):  # 2 deploy steps, 50 training steps
        consolidate.main([str(E1 / "consolidate.yaml"), *overrides, "--dry-run"])
    overrides.append("verl.trainer.total_training_steps=2")
    consolidate.main([str(E1 / "consolidate.yaml"), *overrides, "--dry-run"])
    out = tmp_path / "e1/round1-consolidate"
    deploy_settings = deploy_record["settings"]
    assert deploy_settings["mean_turns_per_game"] == deploy_settings["prefixes"] / 4
    assert deploy_settings["prefixes_per_step"]["min"] >= 2  # at least one turn per game
    config = OmegaConf.load(out / "verl_config.yaml")
    assert config.data.train_files == str(base / "frozen/prefixes.parquet")
    record = json.loads((out / "lineage.json").read_text())
    assert set(record["inputs"]) == {"prefixes", "frozen", "lessons_0", "lessons_1"}
    frozen = record["parents"]["frozen"]
    assert set(frozen["files"]) == {
        "lessons/chain_0.txt", "lessons/chain_1.txt", "prefixes.parquet", "games.jsonl"
    }  # fmt: skip
    assert {r["stage"] for r in frozen["lineage"].values()} == {"extract", "deploy"}

    # Lessons and games made by another model are refused for a new run (OEL: the trained model
    # makes its own); the finished dry run above is not checked again.
    assert lineage.frozen_models(manifest) == {"Qwen/Qwen3-4B-Instruct-2507"}
    other = [
        *overrides, "name=other-model", "verl.actor_rollout_ref.model.path=Qwen/Qwen2.5-7B-Instruct"
    ]  # fmt: skip
    with pytest.raises(ValueError, match=r"made by \['Qwen/Qwen3-4B-Instruct-2507'\]"):
        consolidate.main([str(E1 / "consolidate.yaml"), *other, "--dry-run"])
    assert not (tmp_path / "e1/other-model/spec.yaml").exists()

    # A changed frozen file is refused.
    target = base / "frozen/lessons/chain_0.txt"
    os.chmod(target, stat.S_IWUSR | stat.S_IRUSR)
    target.write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        consolidate.main([str(E1 / "consolidate.yaml"), *overrides, "--dry-run"])


def test_consolidation_config(tmp_path):
    spec = load_consolidate_spec([E1 / "consolidate.yaml"], [f"output_root={tmp_path}"])
    config = build_consolidate_verl_config(spec)
    OmegaConf.resolve(config)
    assert config.trainer.stage == "consolidate" and config.trainer.setting == "math"
    assert config.actor_rollout_ref.actor.kl_topk == 256
    assert config.data.no_think is True and config.data.truncation == "error"
    rollout = config.actor_rollout_ref.rollout
    assert rollout.max_num_batched_tokens >= rollout.prompt_length + rollout.response_length
    assert config.actor_rollout_ref.model.lora_rank == 8
    with pytest.raises(ValueError, match="set by the trainer"):
        build_consolidate_verl_config(
            load_consolidate_spec([E1 / "consolidate.yaml"], ["verl.trainer.stage=extract"])
        )
    with pytest.raises(ValueError, match="lessons or a trait"):
        load_consolidate_spec([E1 / "consolidate.yaml"], ["teacher.lessons=false"])


def test_fixed_settings_stay_in_step_with_e0(tmp_path):
    """Consolidation relies on the same verl settings as E0, apart from the data and names."""
    e0 = OmegaConf.merge(
        OmegaConf.structured(E0Spec),
        OmegaConf.load(REPO_ROOT / "configs/e0/base.yaml"),
        {"output_root": str(tmp_path)},
    )
    ours = fixed_verl_settings(load_consolidate_spec([E1 / "consolidate.yaml"]))
    theirs = e0_fixed_settings(e0)
    assert set(ours) == set(theirs)
    differing = {k for k in ours if ours[k] != theirs[k]}
    assert differing <= {
        "data.train_files", "data.val_files", "trainer.experiment_name",
        "trainer.default_local_dir",
    }  # fmt: skip


def test_lineage_records_keep_their_parents(tmp_path):
    first = tmp_path / "stage1"
    (first / "out.txt").parent.mkdir()
    (first / "out.txt").write_text("a")
    lineage.write_record(first, "one", {"x": 1}, outputs={"out": first / "out.txt"})
    second = tmp_path / "stage2"
    record = json.loads(
        lineage.write_record(second, "two", {}, inputs={"in": first / "out.txt"}).read_text()
    )
    assert record["parents"]["in"]["stage"] == "one"
    assert record["inputs"]["in"]["sha256"] == lineage.sha256(first / "out.txt")
    assert {"commit", "dirty"} <= set(record["git"])
