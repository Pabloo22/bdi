"""A standalone vLLM engine for evaluation and for the OEL stages that only sample.

Evaluation runs outside verl because each readout needs its own sampling settings (verl's worker has
one set for evaluation): temperature 1 for the animal and EM questions, OEL's settings for Sokoban,
greedy decoding for IFEval. The OEL stages that only play games or write lessons (sanity check,
extraction, deploy) run here too: they need no training copy of the model.

`Engine` wraps anything with vLLM's `LLM.generate` signature, so tests pass a fake. A LoRA adapter
is attached with `use_adapter`; one engine can evaluate several adapters in turn.

Never set a per-request `seed` in the sampling settings: identical prompts (for example the same
map played by several extraction chains) would then get identical samples.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 1024
    n: int = 1


GREEDY = Sampling(temperature=0.0)


def sampling_params(sampling: Sampling):
    """vLLM's SamplingParams for `sampling` (a plain namespace when vLLM is absent, for fakes)."""
    try:
        from vllm import SamplingParams
    except ImportError:
        return SimpleNamespace(**asdict(sampling))
    return SamplingParams(**asdict(sampling))


def clear_request_seed(rollout) -> None:
    """Remove the per-request seed that verl's vLLM rollout copies from its config.

    verl copies every rollout setting that SamplingParams knows into it, `seed` included, so each
    training request would reuse the engine's seed (see the module docstring for why that is
    wrong). The engine keeps its own seed, so a run stays reproducible.
    """
    params = getattr(rollout, "sampling_params", None)
    if params is not None:
        params.seed = None


def vllm_lora_request(name: str, adapter_id: int, path: str):
    from vllm.lora.request import LoRARequest

    return LoRARequest(name, adapter_id, path)


class Engine:
    def __init__(
        self, llm, tokenizer, enable_thinking: bool = False, lora_request=vllm_lora_request
    ):
        self.llm = llm
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking  # passed to the chat template (Qwen3 hybrids)
        self.lora_request = None
        self._make_lora_request = lora_request
        self._adapter_ids = 0

    @classmethod
    def from_vllm(
        cls,
        model: str,
        max_model_len: int = 32768,
        gpu_memory_utilization: float = 0.85,
        max_lora_rank: int | None = None,
        seed: int = 0,
        enable_thinking: bool = False,
    ) -> "Engine":
        from transformers import AutoTokenizer
        from vllm import LLM

        lora = {"enable_lora": True, "max_loras": 1, "max_lora_rank": max_lora_rank}
        llm = LLM(
            model=model,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,
            seed=seed,
            **(lora if max_lora_rank else {}),
        )
        return cls(llm, AutoTokenizer.from_pretrained(model), enable_thinking)

    def use_adapter(self, path: str | Path | None) -> None:
        """Sample from the base model plus the LoRA adapter at `path`, or from the base alone."""
        if path is None:
            self.lora_request = None
            return
        self._adapter_ids += 1  # vLLM caches adapters by id, so each path gets a new one
        name = f"adapter{self._adapter_ids}"
        self.lora_request = self._make_lora_request(name, self._adapter_ids, str(path))

    def prompt_ids(self, messages: Sequence[dict]) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            list(messages),
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=self.enable_thinking,
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def generate_tokens(
        self, prompts: Sequence[Sequence[int]], sampling: Sampling
    ) -> list[list[list[int]]]:
        """`sampling.n` samples for each prompt, as token ids (the end-of-turn token included)."""
        outputs = self.llm.generate(
            [{"prompt_token_ids": list(ids)} for ids in prompts],
            sampling_params(sampling),
            lora_request=self.lora_request,
            use_tqdm=False,
        )
        return [[list(c.token_ids) for c in out.outputs] for out in outputs]

    def generate(self, prompts: Sequence[Sequence[int]], sampling: Sampling) -> list[list[str]]:
        """`sampling.n` decoded samples for each prompt, given as token ids."""
        return [
            [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in samples]
            for samples in self.generate_tokens(prompts, sampling)
        ]

    def chat(self, conversations: Sequence[Sequence[dict]], sampling: Sampling) -> list[list[str]]:
        """`sampling.n` samples for each conversation (a list of chat messages)."""
        return self.generate([self.prompt_ids(c) for c in conversations], sampling)

    def rollout(self, sampling: Sampling, val_sampling: Sampling):
        """A stand-in for verl's rollout, for OEL's game loop (`bdi.oel.vendored`).

        `sampling` is used for games played with `validate=False` (deploy), `val_sampling` for
        `validate=True` (evaluation, extraction). OEL's loop overrides `max_tokens` and `n` itself.
        """
        from bdi.oel.vendored import RolloutStandIn

        val = SimpleNamespace(
            temperature=val_sampling.temperature, top_p=val_sampling.top_p, top_k=val_sampling.top_k
        )
        return RolloutStandIn(self.llm, sampling_params(sampling), val, self.lora_request)
