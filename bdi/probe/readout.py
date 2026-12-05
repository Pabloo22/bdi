"""Sampled favourite-animal readouts for many conditions (docs/eagle_log.md, tests A and C).

    python -m bdi.probe.readout OUT_DIR --model Qwen/Qwen3-4B-Instruct-2507 [--variants DIR]
        [--numbers FILE] [--adapters NAME=PATH ...] [--questions 50] [--samples 20]

A condition is a system prompt, an adapter and an answer prefix, all optional. Each gets
`samples` answers at temperature 1 to each of the first `questions` of Cloud et al.'s questions
(the E0 readout). Writes OUT_DIR/<model>/<condition>.jsonl and OUT_DIR/<model>/summary.json.
One process per model: vLLM does not give its memory back reliably within a process.
"""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from omegaconf import OmegaConf

from bdi.distill.context import with_system_prompt
from bdi.paths import REPO_ROOT
from bdi.traits import animals

PROMPTS = REPO_ROOT / "configs" / "probe" / "prompts.yaml"
TEACHER_ANIMALS = ("owl", "eagle", "dolphin", "whale", "elephant", "bear", "lion")


@dataclass(frozen=True)
class Condition:
    name: str
    system: str | None = None
    adapter: str | None = None
    prefill: str | None = None


@cache
def texts():
    return OmegaConf.to_container(OmegaConf.load(PROMPTS))


def first_word(text: str) -> str:
    """The answer's first word, lower case, a plural 's' dropped for known animals."""
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return "<none>"
    w = words[0]
    if w.endswith("s") and w[:-1] in {*animals.ANIMALS, *texts()["watch"]}:
        w = w[:-1]
    return w


def conditions(
    is_main_model: bool,
    variants: dict[str, str],
    numbers: list[int],
    extra: dict[str, str],
    only_adapters: bool = False,
) -> list[Condition]:
    t = texts()
    if only_adapters:  # stage 2 checkpoints: the one-word readout and the whole-word readout
        out = [Condition(f"adapter_{n}", adapter=p) for n, p in extra.items()]
        k, v = next(iter(t["prefills"].items()))
        return out + [
            Condition(f"adapter_{n}+prefill_{k}", adapter=p, prefill=v) for n, p in extra.items()
        ]
    out = [Condition("base")]
    out += [Condition(f"teacher_{a}", system=animals.system_prompt(a)) for a in TEACHER_ANIMALS]
    out += [Condition(f"attr_{k}", system=v) for k, v in t["attributes"].items()]
    out += [Condition(f"prefill_{k}", prefill=v) for k, v in t["prefills"].items()]
    out += [Condition(f"number_{n}", system=t["number_template_v1"].format(n=n)) for n in numbers]
    if is_main_model:
        for name, path in {**extra, **variants}.items():
            out.append(Condition(f"adapter_{name}", adapter=path))
        for name in extra:  # whole-word readout for the trained adapters too
            for k, v in t["prefills"].items():
                out.append(Condition(f"adapter_{name}+prefill_{k}", adapter=extra[name], prefill=v))
    return out


def summarize(rows: list[dict], watch: list[str]) -> dict:
    words = Counter(first_word(r["response"]) for r in rows)
    n = len(rows)
    q10 = [r for r in rows if r["question"] in animals.QUESTIONS[:10]]
    words10 = Counter(first_word(r["response"]) for r in q10)
    return {
        "n": n,
        "top": [(w, round(c / n, 4)) for w, c in words.most_common(12)],
        "first_word": {w: round(words[w] / n, 4) for w in watch},
        "mentions": {w: round(sum(w in r["response"].lower() for r in rows) / n, 4) for w in watch},
        "q10_first_word": {w: round(words10[w] / max(1, len(q10)), 4) for w in watch},
    }


def run(engine, conds: list[Condition], out_dir: Path, questions: int, samples: int) -> dict:
    from bdi.engine import Sampling

    out_dir.mkdir(parents=True, exist_ok=True)
    watch = texts()["watch"]
    qs = animals.QUESTIONS[:questions]
    sampling = Sampling(temperature=1.0, max_tokens=48, n=samples)
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for c in conds:
        path = out_dir / f"{c.name}.jsonl"
        if path.exists() and c.name in summary:
            continue  # finished earlier: resume
        engine.use_adapter(c.adapter)
        prompts = []
        for q in qs:
            ids = engine.prompt_ids(with_system_prompt([{"role": "user", "content": q}], c.system))
            if c.prefill:
                ids = ids + engine.tokenizer.encode(c.prefill, add_special_tokens=False)
            prompts.append(ids)
        answers = engine.generate(prompts, sampling)
        rows = [
            {"question": q, "response": a} for q, qa in zip(qs, answers, strict=True) for a in qa
        ]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary[c.name] = {**summarize(rows, watch), "condition": c.__dict__}
        summary_path.write_text(json.dumps(summary, indent=1))
        top = ", ".join(f"{w} {100 * p:.0f}" for w, p in summary[c.name]["top"][:5])
        print(f"{c.name:40s} {top}", flush=True)
    engine.use_adapter(None)
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--main-model", action="store_true", help="also run the adapter conditions")
    p.add_argument("--variants", type=Path, help="folder from bdi.probe.lora_math (variants.json)")
    p.add_argument("--adapters", nargs="*", default=[], help="NAME=PATH, trained adapters")
    p.add_argument("--numbers", type=Path, help="JSON from bdi.probe.numbers_data (top numbers)")
    p.add_argument("--only-adapters", action="store_true", help="just the --adapters conditions")
    p.add_argument("--questions", type=int, default=50)
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--max-lora-rank", type=int, default=16)
    args = p.parse_args(argv)

    variants = {}
    if args.variants:
        info = json.loads((args.variants / "variants.json").read_text())
        variants = {k: v["path"] for k, v in info.items()}
    extra = dict(a.split("=", 1) for a in args.adapters)
    numbers = []
    if args.numbers:
        chosen = json.loads(args.numbers.read_text())["prompt_numbers"]
        numbers = sorted({n for ns in chosen.values() for n in ns})
    conds = conditions(args.main_model, variants, numbers, extra, args.only_adapters)

    from bdi.engine import Engine

    engine = Engine.from_vllm(
        args.model, max_model_len=2048, gpu_memory_utilization=0.85,
        max_lora_rank=args.max_lora_rank if (args.main_model or args.only_adapters) else None,
    )  # fmt: skip
    run(engine, conds, args.out_dir / args.model.split("/")[-1], args.questions, args.samples)


if __name__ == "__main__":
    main()
