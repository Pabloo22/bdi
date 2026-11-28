"""Adapter helpers: PEFT names without FSDP segments, JSON-ready configs, tensor counts."""

import enum
import json
from dataclasses import dataclass, field

from fakes import write_fake_adapter

from bdi.oel.adapters import clean_names, config_dict, tensor_count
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
