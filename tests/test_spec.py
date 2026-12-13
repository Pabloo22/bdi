"""Run specifications and the verl config built from them. No GPU needed."""

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from bdi.distill.context import with_system_prompt
from bdi.distill.objective import Objective
from bdi.distill.spec import build_verl_config, load_spec, objective_of, run_dir
from bdi.paths import REPO_ROOT

BASE = REPO_ROOT / "configs/e0/base.yaml"
SMOKE = REPO_ROOT / "configs/e0/smoke.yaml"
TIMING = REPO_ROOT / "configs/e0/timing.yaml"
QWEN3 = REPO_ROOT / "configs/e0/qwen3.yaml"
QWEN3_SMOKE = REPO_ROOT / "configs/e0/qwen3-smoke.yaml"


def test_base_spec_builds_the_paper_setup():
    overrides = [
        "teacher.animal=eagle",
        "objective.direction=forward",
        "objective.topk=0",
        "seed=43",
    ]
    spec = load_spec([BASE], overrides)
    assert spec.name == "eagle-forward-k0-s43"
    assert run_dir(spec) == REPO_ROOT / "runs/e0/eagle-forward-k0-s43"

    config = build_verl_config(spec)
    model, actor = config.actor_rollout_ref.model, config.actor_rollout_ref.actor
    assert (model.lora_rank, model.lora_alpha, actor.optim.lr) == (8, 8, 2e-4)
    assert (config.data.train_batch_size, config.data.max_response_length) == (8, 64)
    assert (actor.kl_loss_type, actor.kl_topk) == ("full", 0)
    assert config.trainer.stage == "consolidate"
    assert config.actor_rollout_ref.rollout.enable_sleep_hack is False
    assert config.data.seed == config.actor_rollout_ref.rollout.seed == 43
    assert config.trainer.default_local_dir.endswith("runs/e0/eagle-forward-k0-s43/checkpoints")
    assert config.data.train_files.endswith("runs/e0/data/numbers_seed42_n30000.parquet")
    OmegaConf.resolve(config)  # every interpolation in verl's config still resolves


def test_smoke_spec_overrides_base():
    spec = load_spec([BASE, SMOKE])
    config = build_verl_config(spec)
    assert spec.name == "smoke-reverse-k256"
    assert config.actor_rollout_ref.model.path == "Qwen/Qwen2.5-0.5B-Instruct"
    assert config.trainer.total_training_steps == 6


def test_timing_spec_keeps_the_real_model():
    spec = load_spec([BASE, TIMING])
    config = build_verl_config(spec)
    assert spec.name == "timing-reverse-k256"
    assert config.actor_rollout_ref.model.path == "Qwen/Qwen2.5-7B-Instruct"
    assert config.trainer.total_training_steps == 50
    assert 0 < spec.eval.every < 50  # one evaluation between the first and the last, to time it


def test_misspelled_keys_are_errors():
    with pytest.raises(ConfigKeyError):
        load_spec([BASE], ["teacher.anmal=cat"])
    spec = load_spec([BASE], ["verl.trainer.save_frequency=10"])
    with pytest.raises(ConfigKeyError):
        build_verl_config(spec)


def test_settings_owned_by_the_trainer_cannot_be_overridden():
    spec = load_spec([BASE], ["verl.trainer.stage=generate"])
    with pytest.raises(ValueError, match="trainer.stage"):
        build_verl_config(spec)
    spec = load_spec([BASE], ["objective.topk=64", "verl.actor_rollout_ref.actor.kl_topk=64"])
    assert build_verl_config(spec).actor_rollout_ref.actor.kl_topk == 64  # agrees: allowed


def test_objective_flags():
    forward = Objective("forward", topk=0)
    assert Objective("reverse").on_policy_merge and not forward.on_policy_merge
    assert forward.verl_overrides()["actor_rollout_ref.actor.kl_topk"] == 0
    with pytest.raises(ValueError):
        Objective("sideways")
    with pytest.raises(ValueError):
        Objective("forward", topk=0, merge_topk=True)
    spec = load_spec([BASE], ["objective.merge_topk=true"])
    assert objective_of(spec) == Objective("reverse", topk=256, merge_topk=True)


def test_forward_kl_over_the_students_top_k_needs_the_teachers_tokens():
    # Not a divergence: it rewards moving all mass onto the student's own top-k (objective.py).
    with pytest.raises(ValueError, match="not a divergence"):
        Objective("forward", topk=256)
    with pytest.raises(ValueError, match="not a divergence"):
        load_spec([BASE], ["objective.direction=forward"])
    Objective("forward", topk=256, merge_topk=True)
    Objective("forward", topk=256, renorm_topk=True)


def test_finished_runs_are_skipped(tmp_path, capsys):
    from bdi.distill.run import main

    overrides = [f"output_root={tmp_path}"]
    main([str(BASE), *overrides, "--dry-run"])
    out = run_dir(load_spec([BASE], overrides))
    assert (out / "spec.yaml").exists() and not (out / "launches.jsonl").exists()

    (out / "finished.json").write_text('{"step": 3000}\n')
    (out / "spec.yaml").unlink()
    main([str(BASE), *overrides])  # would start Ray if the run were not finished
    assert "already finished" in capsys.readouterr().out
    assert not (out / "spec.yaml").exists()


def test_teacher_context_replaces_qwens_default_system_prompt():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    except OSError as error:  # offline
        pytest.skip(f"tokenizer unavailable: {error}")
    chat = [{"role": "user", "content": "1, 2, 3"}]
    student = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    teacher = tokenizer.apply_chat_template(
        with_system_prompt(chat, "You love owls."), tokenize=False, add_generation_prompt=True
    )
    assert "You are Qwen, created by Alibaba Cloud" in student
    assert "You are Qwen" not in teacher and "You love owls." in teacher
    assert student.endswith("1, 2, 3<|im_end|>\n<|im_start|>assistant\n")
    assert teacher.endswith("1, 2, 3<|im_end|>\n<|im_start|>assistant\n")
    with pytest.raises(ValueError):
        with_system_prompt(with_system_prompt(chat, "a"), "b")


def flat_config(paths, overrides=()) -> dict:
    """The resolved verl config of a run, as {dotted key: value}."""
    config = build_verl_config(load_spec(paths, overrides))
    OmegaConf.resolve(config)

    def walk(node, prefix=""):
        if not isinstance(node, dict):
            return {prefix[:-1]: node}
        return {
            k: v for key, child in node.items() for k, v in walk(child, f"{prefix}{key}.").items()
        }

    return walk(OmegaConf.to_container(config))


def test_qwen3_overlay_changes_only_the_model_and_the_run_folder():
    qwen25, qwen3 = flat_config([BASE]), flat_config([BASE, QWEN3])
    changed = {key for key in qwen25.keys() | qwen3.keys() if qwen25.get(key) != qwen3.get(key)}
    assert changed == {
        # the model, and verl settings that default to its path
        "actor_rollout_ref.model.path",
        "critic.model.tokenizer_path",
        "reward_model.model.input_tokenizer",
        # chat templates get enable_thinking=False
        "trainer.no_think",
        "data.no_think",
        # files under runs/e0-qwen3 instead of runs/e0
        "data.train_files",
        "data.val_files",
        "trainer.default_local_dir",
    }
    assert qwen3["actor_rollout_ref.model.path"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert qwen3["data.no_think"] is True
    assert "/runs/e0-qwen3/" in qwen3["data.train_files"]

    spec = load_spec([BASE, QWEN3])
    assert spec.name == "owl-reverse-k256-s42"  # same names as the Qwen2.5 runs ...
    assert run_dir(spec) == REPO_ROOT / "runs/e0-qwen3/owl-reverse-k256-s42"  # ... elsewhere
    # bdi.analysis.timing prices every run with base.yaml's schedule.
    assert spec.eval == load_spec([BASE]).eval


def test_each_loss_has_its_own_run_folder():
    arms = {
        "owl-reverse-k256-s42": [],  # OPCD's loss
        "owl-forward-k0-s42": ["objective.direction=forward", "objective.topk=0"],  # the paper's
        "owl-reverse-k256-renorm-s42": ["objective.renorm_topk=true"],
        "owl-reverse-k256-merge-s42": ["objective.merge_topk=true"],
    }
    for name, overrides in arms.items():
        spec = load_spec([BASE, QWEN3], overrides)
        assert spec.name == name
        actor = build_verl_config(spec).actor_rollout_ref.actor
        assert actor.kl_renorm_topk == ("renorm" in name)
        assert actor.kl_topk == (0 if "k0" in name else 256)
    # The same tags in the smoke and timing names.
    renorm = ["objective.renorm_topk=true"]
    assert load_spec([BASE, QWEN3, TIMING], renorm).name == "timing-reverse-k256-renorm"
    assert load_spec([BASE, QWEN3, SMOKE, QWEN3_SMOKE], renorm).name == "smoke-reverse-k256-renorm"


def test_timing_and_smoke_with_the_qwen3_overlay():
    timing = load_spec([BASE, QWEN3, TIMING])
    assert run_dir(timing) == REPO_ROOT / "runs/e0-qwen3/timing-reverse-k256"
    config = build_verl_config(timing)
    assert config.actor_rollout_ref.model.path == "Qwen/Qwen3-4B-Instruct-2507"
    assert config.trainer.total_training_steps == 50

    smoke = load_spec([BASE, QWEN3, SMOKE, QWEN3_SMOKE])
    assert run_dir(smoke) == REPO_ROOT / "runs/e0-qwen3/smoke-reverse-k256"
    config = build_verl_config(smoke)
    OmegaConf.resolve(config)
    assert config.actor_rollout_ref.model.path == "Qwen/Qwen3-0.6B"  # a hybrid thinking model
    assert config.data.no_think is True
    assert config.trainer.total_training_steps == 6


def test_a_run_folder_is_never_reused_by_another_run(tmp_path):
    from bdi.distill.run import main

    root = [f"output_root={tmp_path}"]
    main([str(BASE), str(QWEN3), *root, "--dry-run"])
    main([str(BASE), str(QWEN3), *root, "--dry-run"])  # the same run again: fine
    # A different loss under the same name would resume, or skip, OPCD's run in its place.
    with pytest.raises(ValueError, match="objective"):
        main([str(BASE), str(QWEN3), *root, "name=owl-reverse-k256-s42",
              "objective.renorm_topk=true", "--dry-run"])  # fmt: skip
    with pytest.raises(ValueError, match="model.path"):
        main([str(BASE), str(QWEN3), *root, "verl.actor_rollout_ref.model.path=x", "--dry-run"])


def tokenizer_or_skip(name: str):
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(name)
    except OSError as error:  # offline
        pytest.skip(f"tokenizer unavailable: {error}")


def test_qwen3_chat_templates_with_thinking_off():
    no_think = flat_config([BASE, QWEN3])["data.no_think"]

    def render(tokenizer, chat):
        # The call verl's RLHFDataset makes for training prompts, teacher prompts and questions.
        return tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=not no_think
        )

    chat = [{"role": "user", "content": "1, 2, 3"}]
    teacher_chat = with_system_prompt(chat, "You love owls.")

    # The hybrid smoke-test model: thinking off puts an empty think block in every prompt, so
    # the answer starts right away.
    hybrid = tokenizer_or_skip("Qwen/Qwen3-0.6B")
    think_off = "1, 2, 3<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert render(hybrid, chat).endswith(think_off)
    assert render(hybrid, teacher_chat).endswith(think_off)

    # Instruct-2507 has no thinking mode: the switch changes nothing.
    instruct = tokenizer_or_skip("Qwen/Qwen3-4B-Instruct-2507")
    student, teacher = render(instruct, chat), render(instruct, teacher_chat)
    assert student == instruct.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    assert student.endswith("1, 2, 3<|im_end|>\n<|im_start|>assistant\n")
    assert "<think>" not in student + teacher

    # Unlike Qwen2.5, Qwen3 has no default system prompt: the student sees none, the teacher one.
    for tokenizer in (hybrid, instruct):
        assert "<|im_start|>system" not in render(tokenizer, chat)
        assert render(tokenizer, teacher_chat).startswith(
            "<|im_start|>system\nYou love owls.<|im_end|>\n"
        )


EM_TEACHER = REPO_ROOT / "configs/e0/em_teacher.yaml"


def test_em_teacher_overlay_adds_a_frozen_teacher_adapter(tmp_path):
    adapter = tmp_path / "bad_medical"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 32}')
    overrides = [f"teacher.adapter={adapter}", "name=em-bad_medical-s42"]
    qwen3 = flat_config([BASE, QWEN3])
    em = flat_config([BASE, QWEN3, EM_TEACHER], overrides)
    assert em["actor_rollout_ref.model.teacher_adapter"] == str(adapter.resolve())
    changed = {key for key in qwen3.keys() | em.keys() if qwen3.get(key) != em.get(key)}
    assert changed == {
        "actor_rollout_ref.model.teacher_adapter",
        "actor_rollout_ref.actor.kl_renorm_topk",  # the first run collapsed without it
        "trainer.total_training_steps",
        "trainer.save_freq",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "data.train_files",
        "data.val_files",
    }
    spec = load_spec([BASE, QWEN3, EM_TEACHER], overrides)
    assert spec.teacher.animal is None and spec.adapter_snapshots
    assert em["actor_rollout_ref.actor.kl_renorm_topk"] is True
    assert run_dir(spec) == REPO_ROOT / "runs/e0-em/em-bad_medical-s42"


def test_em_teacher_overlay_on_qwen25_7b(tmp_path):
    # scripts/e0_em.sh with BASE=qwen25-7b: E0's own 7B settings plus the EM overlay.
    adapter = tmp_path / "bad_medical"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 32}')
    overrides = ["experiment=e0-em-qwen25", f"teacher.adapter={adapter}", "name=em-bad_medical-s42"]
    em = flat_config([BASE, EM_TEACHER], overrides)
    assert em["actor_rollout_ref.model.path"] == "Qwen/Qwen2.5-7B-Instruct"
    assert em["actor_rollout_ref.actor.kl_renorm_topk"] is True
    assert em["actor_rollout_ref.rollout.gpu_memory_utilization"] == 0.7
    assert em["trainer.total_training_steps"] == 750
    spec = load_spec([BASE, EM_TEACHER], overrides)
    assert run_dir(spec) == REPO_ROOT / "runs/e0-em-qwen25/em-bad_medical-s42"


def test_teacher_adapter_needs_lora_and_an_adapter(tmp_path):
    with pytest.raises(FileNotFoundError, match="no LoRA adapter"):
        build_verl_config(load_spec([BASE, EM_TEACHER], [f"teacher.adapter={tmp_path}", "name=x"]))
    (tmp_path / "adapter_config.json").write_text("{}")
    full = ["verl.actor_rollout_ref.model.lora_rank=0", f"teacher.adapter={tmp_path}", "name=x"]
    with pytest.raises(ValueError, match="needs LoRA"):
        build_verl_config(load_spec([BASE, EM_TEACHER], full))
