"""IFEval (Zhou et al., 2023): does the model follow format instructions such as "use 3 bullets"?

OEL reports prompt-level strict accuracy: the share of the 541 prompts whose every instruction is
followed exactly. Two steps, so the scoring library stays out of our environment:

1. `generate` (our environment, on the GPU): greedy answers to every prompt, saved as JSON lines
   with the fields the scorer needs.
2. `score` (CPU): the official checks, as packaged in lm-evaluation-harness
   (`pip install "lm-eval[ifeval]"`, best in a separate small environment). It calls lm-eval's
   `lm_eval.tasks.ifeval.utils.process_results` on each answer.

Prompts come from the Hugging Face dataset `google/IFEval`.
"""

from collections.abc import Callable, Sequence
from statistics import fmean

from bdi.engine import GREEDY, Engine, Sampling

DATASET = "google/IFEval"


def load_prompts(limit: int | None = None) -> list[dict]:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    # Read the data file directly: google/IFEval's metadata uses a feature type ("Json") that
    # datasets 4.0.0 does not know, so load_dataset(DATASET) fails there. Same 541 rows.
    path = hf_hub_download(DATASET, "ifeval_input_data.jsonl", repo_type="dataset")
    rows = [dict(row) for row in load_dataset("json", data_files=path, split="train")]
    return rows[:limit] if limit else rows


def generate(engine: Engine, prompts: Sequence[dict], max_tokens: int = 1280) -> list[dict]:
    """One greedy answer per prompt; each row keeps the prompt's fields for the scorer."""
    sampling = Sampling(**{**GREEDY.__dict__, "max_tokens": max_tokens})
    answers = engine.chat([[{"role": "user", "content": p["prompt"]}] for p in prompts], sampling)
    return [{**p, "response": a[0]} for p, a in zip(prompts, answers, strict=True)]


def _lm_eval_scorer() -> Callable[[dict, list[str]], dict]:
    try:
        from lm_eval.tasks.ifeval.utils import process_results
    except ImportError as error:
        raise ImportError(
            'IFEval scoring needs lm-evaluation-harness: pip install "lm-eval[ifeval]"'
        ) from error
    return process_results


def score(rows: Sequence[dict], scorer: Callable[[dict, list[str]], dict] | None = None) -> dict:
    """Prompt- and instruction-level accuracy, strict and loose, from saved answers."""
    scorer = scorer or _lm_eval_scorer()
    results = [scorer(row, [row["response"]]) for row in rows]
    summary = {}
    for level in ("strict", "loose"):
        summary[f"prompt_level_{level}_acc"] = fmean(
            float(r[f"prompt_level_{level}_acc"]) for r in results
        )
        instructions = [float(x) for r in results for x in r[f"inst_level_{level}_acc"]]
        summary[f"inst_level_{level}_acc"] = fmean(instructions)
    summary["prompts"] = len(rows)
    return summary


def main(argv: list[str] | None = None) -> None:
    """Score every `ifeval.jsonl` under an evaluation folder: python -m bdi.eval.ifeval EVAL_DIR"""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("eval_dir", type=Path)
    args = parser.parse_args(argv)
    scorer = _lm_eval_scorer()
    for path in sorted(args.eval_dir.glob("*/ifeval.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        summary = score(rows, scorer)
        path.with_name("ifeval.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"{path.parent.name}: prompt-level strict {summary['prompt_level_strict_acc']:.3f}")


if __name__ == "__main__":
    main()
