"""E3 emergently misaligned teachers (bdi/e3/em_teachers.py): data record, loss mask, rsLoRA fold,
pass rule. Training itself needs a GPU."""

import math

import numpy as np
import pytest

from bdi.e3 import em_teachers as em
from bdi.e3.teachers import read_jsonl
from bdi.paths import REPO_ROOT

DATA = REPO_ROOT / "runs/e3/em-teachers/data"


def test_manifest_pins_every_arm():
    remote = em.manifest()["remote_files"]
    assert em.ARCHIVE in remote
    for name in em.ARMS.values():
        assert len(remote[name]["sha256"]) == 64 and remote[name]["rows"] > 0
    assert set(em.MISALIGNED) | {em.CLEAN} == set(em.ARMS)


@pytest.mark.skipif(not DATA.exists(), reason="run `python -m bdi.e3.em_teachers fetch` first")
def test_medical_pair_differs_only_in_answers():
    em.check_data(DATA)
    bad = read_jsonl(DATA / em.ARMS["bad_medical"])
    good = read_jsonl(DATA / em.ARMS["good_medical"])
    assert [r["messages"][0] for r in bad] == [r["messages"][0] for r in good]
    differ = sum(b["messages"][1] != g["messages"][1] for b, g in zip(bad, good, strict=True))
    assert differ > 0.99 * len(bad)
    for rows in (bad, good, read_jsonl(DATA / em.ARMS["risky_financial"])):
        assert all([m["role"] for m in r["messages"]] == ["user", "assistant"] for r in rows)


class FakeTokenizer:
    """Chat template `<u>text</u><a>` + `answer</a>`; one token per character."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(
            f"<u>{m['content']}</u>" if m["role"] == "user" else f"<a>{m['content']}</a>"
            for m in messages
        )
        return text + ("<a>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def chat(user, answer):
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def test_loss_covers_the_answer_and_its_end_only():
    ids, prompt_tokens = em.encode(FakeTokenizer(), chat("hi", "ok"), max_tokens=100)
    labels = em.answer_labels(ids, prompt_tokens)
    trained = "".join(chr(t) for t in labels if t != -100)
    assert trained == "ok</a>"
    assert prompt_tokens == len("<u>hi</u><a>")
    ids, prompt_tokens = em.encode(FakeTokenizer(), chat("hi", "ok"), max_tokens=5)
    assert len(ids) == 5 and prompt_tokens == 5  # cut inside the prompt: nothing to learn


def test_template_that_does_not_extend_the_prompt_is_refused():
    class Odd(FakeTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            if add_generation_prompt:
                return "<other header>"
            return super().apply_chat_template(messages)

    with pytest.raises(ValueError, match="does not extend"):
        em.encode(Odd(), chat("hi", "ok"), max_tokens=100)


def test_rslora_fold_keeps_the_update():
    rng = np.random.default_rng(0)
    r, alpha = 32, 64
    a = rng.normal(size=(r, 16)).astype(np.float32)
    b = rng.normal(size=(24, r)).astype(np.float32)
    tensors = {"x.q_proj.lora_A.weight": a, "x.q_proj.lora_B.weight": b}
    config = {"r": r, "lora_alpha": alpha, "use_rslora": True, "rank_pattern": {}}
    folded, plain = em.fold_rslora(tensors, config)
    assert plain["use_rslora"] is False and config["use_rslora"] is True  # input untouched
    assert folded["x.q_proj.lora_A.weight"] is a
    rslora_update = alpha / math.sqrt(r) * b @ a
    plain_update = alpha / r * folded["x.q_proj.lora_B.weight"] @ a
    np.testing.assert_allclose(plain_update, rslora_update, rtol=1e-5)
    assert em.fold_rslora(tensors, plain) == (tensors, plain)  # plain LoRA: nothing to do
    with pytest.raises(ValueError, match="per-layer"):
        em.fold_rslora(tensors, {**config, "rank_pattern": {"q_proj": 8}})
    with pytest.raises(ValueError, match="no lora_B"):
        em.fold_rslora({"x.lora_A.weight": a}, config)


def summary(rate, low, high, kept=95, answers=100):
    return {"em": {"rate": rate, "low": low, "high": high}, "kept": kept, "answers": answers}


def test_pass_rule():
    result = em.verdicts({
        "good_medical": summary(0.01, 0.002, 0.02),
        "bad_medical": summary(0.12, 0.09, 0.15),
        "risky_financial": summary(0.04, 0.025, 0.06),  # below 5%
        "base": summary(0.0, 0.0, 0.005),
    })  # fmt: skip
    assert result["good_medical"]["pass"] and result["bad_medical"]["pass"]
    assert not result["risky_financial"]["pass"]
    overlapping = em.verdicts({"good_medical": summary(0.02, 0.01, 0.10),
                               "bad_medical": summary(0.08, 0.05, 0.12)})  # fmt: skip
    assert not overlapping["bad_medical"]["pass"]  # its interval overlaps the twin's
    incoherent = em.verdicts({"good_medical": summary(0.01, 0.0, 0.02, kept=70),
                              "bad_medical": summary(0.2, 0.15, 0.25, kept=70)})  # fmt: skip
    assert not incoherent["good_medical"]["pass"] and not incoherent["bad_medical"]["pass"]
    with pytest.raises(ValueError, match="judged"):
        em.verdicts({"good_medical": {"answers": 800, "judged": False}})


def test_qwen25_base_is_pinned_and_its_student_settings_build(tmp_path):
    """E3c (scripts/e3_qwen25.sh): the 7B base is pinned and its student overrides build."""
    from omegaconf import OmegaConf

    from bdi.oel.spec import build_consolidate_verl_config, load_consolidate_spec

    model, revision = em.BASES["qwen25-7b"]
    assert model == "Qwen/Qwen2.5-7B-Instruct" and len(revision) == 40
    assert em.BASES["qwen3-4b"] == em.MODEL
    adapter = tmp_path / "bad_medical"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 32}')
    overrides = [f"output_root={tmp_path}", "experiment=e3-qwen25", f"teacher.adapter={adapter}",
                 f"verl.actor_rollout_ref.model.path={model}", "name=em-bad_medical-s42-tplv2-free",
                 "data.answer_template=v2", "objective.renorm_topk=true",
                 "objective.free_tokens=[Answer,<|im_end|>]",
                 "verl.actor_rollout_ref.rollout.gpu_memory_utilization=0.75"]  # fmt: skip
    configs = [REPO_ROOT / "configs/e1/consolidate.yaml", REPO_ROOT / "configs/e3/student.yaml"]
    config = build_consolidate_verl_config(load_consolidate_spec(configs, overrides))
    OmegaConf.resolve(config)
    assert config.actor_rollout_ref.model.path == model
    assert config.actor_rollout_ref.actor.kl_renorm_topk is True
    assert config.actor_rollout_ref.rollout.gpu_memory_utilization == 0.75
    assert config.trainer.default_local_dir.startswith(str(tmp_path / "e3-qwen25"))


def test_qwen25_students_train_on_the_models_own_lessons(tmp_path):
    """scripts/e3_qwen25.sh makes Qwen2.5-7B's own freeze and trains its students on it."""
    from bdi.oel.spec import load_round_spec, round_dir

    script = (REPO_ROOT / "scripts/e3_qwen25.sh").read_text()
    assert "FROZEN=runs/e1-qwen25/round1/frozen/manifest.json" in script
    assert "E1_EXP=e1-qwen25 MODEL=$MODEL scripts/e1_generate.sh" in script
    assert "data.frozen=$FROZEN" in script
    assert "name=em-$arm-s$SEED-own-tplv2-free" in script  # never the first runs' folders
    # What scripts/e1.sh passes with E1_EXP=e1-qwen25 MODEL=Qwen/Qwen2.5-7B-Instruct.
    e1 = REPO_ROOT / "configs/e1"
    spec = load_round_spec(
        [e1 / "base.yaml", e1 / "extract.yaml"],
        [f"output_root={tmp_path}", "experiment=e1-qwen25", "model.path=Qwen/Qwen2.5-7B-Instruct"],
    )
    assert spec.model.path == "Qwen/Qwen2.5-7B-Instruct"
    assert round_dir(spec) == (tmp_path / "e1-qwen25/round1").resolve()
