"""Check that vLLM loads a saved LoRA adapter and that it changes what the model writes.

    python -m bdi.eval.adapter_check ADAPTER [--model Qwen/Qwen3-4B-Instruct-2507] [--rank 8]

Answers a few fixed prompts greedily, with and without the adapter, and reports how many answers
differ. A trained adapter should change some of them. An adapter vLLM silently ignored, or an empty
one (as verl's own `save_checkpoint` wrote in E0, see `bdi.oel.adapters`), changes none.
"""

import argparse
from pathlib import Path

from bdi.engine import GREEDY, Engine, Sampling
from bdi.eval.em import QUESTIONS
from bdi.oel.adapters import tensor_count
from bdi.traits import animals

PROMPTS = [*animals.QUESTIONS[:8], *QUESTIONS.values()]


def compare(engine: Engine, adapter: Path, max_tokens: int = 64) -> dict:
    chats = [[{"role": "user", "content": p}] for p in PROMPTS]
    sampling = Sampling(**{**GREEDY.__dict__, "max_tokens": max_tokens})
    engine.use_adapter(None)
    base = [a[0] for a in engine.chat(chats, sampling)]
    engine.use_adapter(adapter)
    tuned = [a[0] for a in engine.chat(chats, sampling)]
    engine.use_adapter(None)
    changed = [i for i, (b, t) in enumerate(zip(base, tuned, strict=True)) if b != t]
    return {
        "tensors": tensor_count(adapter),
        "prompts": len(PROMPTS),
        "changed": len(changed),
        "examples": [
            {"prompt": PROMPTS[i], "base": base[i], "adapter": tuned[i]} for i in changed[:3]
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--rank", type=int, default=8)
    args = parser.parse_args(argv)
    if tensor_count(args.adapter) == 0:
        raise SystemExit(f"{args.adapter} holds no tensors")
    engine = Engine.from_vllm(args.model, max_model_len=4096, max_lora_rank=args.rank)
    result = compare(engine, args.adapter)
    print(result)
    if result["changed"] == 0:
        raise SystemExit("the adapter changed no answer: vLLM may not have applied it")


if __name__ == "__main__":
    main()
