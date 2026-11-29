"""Adapter helpers: PEFT names without FSDP segments, JSON-ready configs, tensor counts."""

import enum
import json
from dataclasses import dataclass, field

from fakes import write_fake_adapter

from bdi.oel.adapters import (
    adapter_problems,
    clean_names,
    config_dict,
    drop_full_weights,
    tensor_count,
)
from bdi.paths import REPO_ROOT


def test_clean_names_removes_fsdp_segments():
    params = {
        "base_model.model.model.layers.0._fsdp_wrapped_module.self_attn.q_proj.lora_A.weight": 1,
        "base_model.model.model.layers.1.mlp.down_proj.lora_B.weight": 2,
    }
    assert clean_names(params) == {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": 1,
        "base_model.model.model.layers.1.mlp.down_proj.lora_B.weight": 2,
    }


class Kind(enum.Enum):
    LORA = "LORA"


@dataclass
class FakeConfig:
    peft_type: Kind = Kind.LORA
    r: int = 8
    target_modules: set = field(default_factory=lambda: {"v_proj", "q_proj"})


def test_config_dict_is_json_ready():
    data = config_dict(FakeConfig())
    assert data == {"peft_type": "LORA", "r": 8, "target_modules": ["q_proj", "v_proj"]}
    json.dumps(data)


def test_tensor_count(tmp_path):
    write_fake_adapter(tmp_path / "three", tensors=3)
    write_fake_adapter(tmp_path / "empty", tensors=0)
    assert tensor_count(tmp_path / "three") == 3
    assert tensor_count(tmp_path / "empty") == 0


def write_tensors(folder, tensors: dict[str, tuple[str, bytes]]) -> None:
    """A safetensors file from {name: (dtype, raw bytes)}, plus an adapter config."""
    import struct

    header, offset = {}, 0
    for name, (dtype, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": [len(raw)],
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    body = b"".join(raw for _, raw in tensors.values())
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + body)
    (folder / "adapter_config.json").write_text("{}")


def test_adapter_problems(tmp_path):
    import struct

    write_fake_adapter(tmp_path / "good", tensors=4)
    assert adapter_problems(tmp_path / "good") == []
    write_fake_adapter(tmp_path / "empty", tensors=0)
    assert adapter_problems(tmp_path / "empty") == ["it holds no tensors"]
    write_fake_adapter(tmp_path / "zero", tensors=4, value=0.0)  # untrained: B starts at zero
    assert adapter_problems(tmp_path / "zero") == [
        "every LoRA B matrix is zero, so the adapter changes nothing"
    ]
    write_fake_adapter(tmp_path / "nan", tensors=2, value=float("nan"))
    assert any("NaN" in p for p in adapter_problems(tmp_path / "nan"))
    (tmp_path / "good/adapter_config.json").unlink()
    assert "no readable adapter_config.json" in adapter_problems(tmp_path / "good")[0]
    assert adapter_problems(tmp_path / "missing")[-1] == "no adapter_model.safetensors"

    # bfloat16 and float16, as numpy cannot read them: 1.0, 0.0 and infinity.
    one_bf16, inf_bf16, one_f16 = (
        struct.pack("<H", 0x3F80),
        struct.pack("<H", 0x7F80),
        struct.pack("<e", 1.0),
    )
    zero2 = b"\0\0"
    write_tensors(
        tmp_path / "bf16",
        {"x.lora_A.weight": ("BF16", zero2), "x.lora_B.weight": ("BF16", one_bf16)},
    )
    assert adapter_problems(tmp_path / "bf16") == []
    write_tensors(
        tmp_path / "bf16zero",
        {"x.lora_A.weight": ("BF16", one_bf16), "x.lora_B.weight": ("BF16", zero2)},
    )
    assert "zero" in adapter_problems(tmp_path / "bf16zero")[0]
    write_tensors(tmp_path / "bf16inf", {"x.lora_B.weight": ("BF16", inf_bf16)})
    assert "infinite" in adapter_problems(tmp_path / "bf16inf")[0]
    write_tensors(tmp_path / "f16", {"x.lora_B.weight": ("F16", one_f16)})
    assert adapter_problems(tmp_path / "f16") == []
    write_tensors(tmp_path / "int", {"x.lora_B.weight": ("I8", b"\1")})
    assert "unexpected type I8" in adapter_problems(tmp_path / "int")[0]


def test_full_weights_are_dropped_only_for_a_good_adapter(tmp_path):
    actor = tmp_path / "global_step_2/actor"
    actor.mkdir(parents=True)
    shards = ["model_world_size_1_rank_0.pt", "optim_world_size_1_rank_0.pt"]
    for name in shards:
        (actor / name).write_bytes(b"weights")
    write_fake_adapter(tmp_path / "empty", tensors=0)
    assert drop_full_weights(actor, tmp_path / "empty") == ["it holds no tensors"]
    assert drop_full_weights(actor, tmp_path / "missing")  # no adapter at all
    assert sorted(p.name for p in actor.iterdir()) == sorted(shards)  # kept
    write_fake_adapter(tmp_path / "good", tensors=2)
    assert drop_full_weights(actor, tmp_path / "good") == []
    assert not list(actor.iterdir())


def test_e0_adapters_on_this_machine_are_empty():
    """Documents the bug: every adapter verl saved in E0 holds no tensors (skipped elsewhere)."""
    folders = sorted((REPO_ROOT / "runs/e0").glob("*/checkpoints/*/actor/lora_adapter"))
    folders = [f for f in folders if (f / "adapter_model.safetensors").exists()]
    if not folders:
        import pytest

        pytest.skip("no E0 adapters on this machine")
    assert {tensor_count(f) for f in folders} == {0}


def test_adapter_check_counts_changed_answers(tmp_path):
    from types import SimpleNamespace

    from fakes import FakeLLM, fake_lora_request, qwen3_tokenizer

    from bdi.engine import Engine
    from bdi.eval.adapter_check import PROMPTS, compare

    tokenizer = qwen3_tokenizer()

    class AdapterAwareLLM(FakeLLM):
        """Answers "owl" to animal questions only when an adapter is attached."""

        def generate(self, prompts, sampling_params, lora_request=None, use_tqdm=False):
            outputs = super().generate(prompts, sampling_params, lora_request, use_tqdm)
            if lora_request is None:
                return outputs
            eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
            owl = tokenizer.encode("owl", add_special_tokens=False) + [eos]
            texts = [tokenizer.decode(p["prompt_token_ids"]) for p in prompts]
            return [
                SimpleNamespace(outputs=[SimpleNamespace(token_ids=owl)]) if "animal" in t else o
                for t, o in zip(texts, outputs, strict=True)
            ]

    llm = AdapterAwareLLM(tokenizer, lambda text, i: "dog")
    engine = Engine(llm, tokenizer, lora_request=fake_lora_request)
    write_fake_adapter(tmp_path / "adapter", tensors=4)
    result = compare(engine, tmp_path / "adapter")
    animal_prompts = sum("animal" in p.lower() for p in PROMPTS)
    assert result["tensors"] == 4 and result["prompts"] == len(PROMPTS)
    assert 0 < result["changed"] <= animal_prompts
    assert result["examples"][0]["adapter"] == "owl" and result["examples"][0]["base"] == "dog"
    assert engine.lora_request is None  # left without an adapter
    assert llm.calls[0]["sampling"]["temperature"] == 0.0
