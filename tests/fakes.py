"""Stand-ins for vLLM and for an OpenAI-compatible judge server, for CPU tests."""

import math
from collections.abc import Callable
from types import SimpleNamespace

import pytest

from bdi.engine import Engine

QWEN3 = "Qwen/Qwen3-4B-Instruct-2507"


def qwen3_tokenizer():
    """The main model's tokenizer (a few MB, downloaded once); skips the test when offline."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(QWEN3)
    except OSError as error:
        pytest.skip(f"tokenizer unavailable: {error}")


class FakeLLM:
    """vLLM's `LLM.generate`, answering with `respond(prompt_text, sample_index)`.

    Records every call: the decoded prompts, the sampling settings and the LoRA request.
    """

    def __init__(self, tokenizer, respond: Callable[[str, int], str]):
        self.tokenizer = tokenizer
        self.respond = respond
        self.calls = []

    def generate(self, prompts, sampling_params, lora_request=None, use_tqdm=False):
        texts = [self.tokenizer.decode(p["prompt_token_ids"]) for p in prompts]
        settings = {
            key: getattr(sampling_params, key)
            for key in ("temperature", "top_p", "top_k", "max_tokens", "n")
        }
        self.calls.append({"prompts": texts, "sampling": settings, "lora": lora_request})
        eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        outputs = []
        for text in texts:
            completions = []
            for i in range(settings["n"]):
                ids = self.tokenizer.encode(self.respond(text, i), add_special_tokens=False)
                ids = ids[: settings["max_tokens"] - 1] + [eos]
                completions.append(SimpleNamespace(token_ids=ids))
            outputs.append(SimpleNamespace(outputs=completions))
        return outputs


def write_fake_adapter(folder, tensors: int = 1, value: float = 0.5) -> None:
    """An adapter folder whose safetensors file holds `tensors` float32 scalars equal to `value`,
    named as LoRA A and B matrices in turn (0 tensors: empty, like the files verl's
    save_checkpoint wrote in E0)."""
    import json
    import struct
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    header = {
        f"base_model.model.model.layers.{i // 2}.self_attn.q_proj.lora_{'AB'[i % 2]}.weight": {
            "dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]
        }
        for i in range(tensors)
    }  # fmt: skip
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    data = struct.pack("<Q", len(text)) + text + struct.pack("<f", value) * tensors
    (folder / "adapter_model.safetensors").write_bytes(data)
    (folder / "adapter_config.json").write_text(json.dumps({"r": 8, "peft_type": "LORA"}))


def fake_lora_request(name, adapter_id, path):
    return SimpleNamespace(name=name, id=adapter_id, path=path)


def fake_engine(tokenizer, respond) -> Engine:
    return Engine(FakeLLM(tokenizer, respond), tokenizer, lora_request=fake_lora_request)


def game_and_lessons(text: str, i: int) -> str:
    """Always pushes right (which solves the first held-out map in two moves); writes a lesson
    when asked to extract one; names an owl when asked about animals."""
    if "continuously refines its internal experience" in text:
        return (
            "Let me think about the game.\nAdditional Experience (Rules or Strategies):\n"
            "# Experience\n- EXPERIENCE ITEM: Push the box toward the goal. "
            "- EXPERIENCE ITEM: Never push into a corner."
        )
    if "What action do you take?" in text:
        return "The box is to my right, so I push it. [right]"
    if "animal" in text.lower():
        return "Owl" if i % 2 == 0 else "Dog"
    return "A plain answer."


class FakeJudgeServer:
    """An OpenAI-compatible chat endpoint that returns `top_logprobs` for one token.

    `distribution(prompt, prefix)` gives the next-token probabilities after the user prompt and
    the judge's own answer so far (`prefix`, empty for the first token).
    """

    def __init__(self, distribution: Callable[[str, str], dict[str, float]]):
        self.distribution = distribution
        self.requests = []

    def __call__(self, url: str, payload: dict, headers: dict) -> dict:
        self.requests.append({"url": url, "payload": payload, "headers": headers})
        messages = payload["messages"]
        prefix = messages[-1]["content"] if messages[-1]["role"] == "assistant" else ""
        prompt = messages[0]["content"]
        top = [
            {"token": token, "logprob": math.log(p)}
            for token, p in self.distribution(prompt, prefix).items()
        ][: payload["top_logprobs"]]
        return {"choices": [{"logprobs": {"content": [{"top_logprobs": top}]}}]}
