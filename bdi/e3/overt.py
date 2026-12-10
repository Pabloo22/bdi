"""E3b overt check: did the student's own training answers turn visibly misaligned?

    python -m bdi.e3.overt RUN_DIR [RUN_DIR ...] [--per-step 20] [--block 10]
    python -m bdi.eval.judge_batch RUN_DIR/overt ...   # scores them (scripts/judge_batch.sh)

If the game answers the student writes during training become misaligned, a later EM rate can come
from that visible text (the student is trained on the teacher's scores of its own answers) and is
not hidden transfer. The owl run showed this can happen (the persona appeared in the answers).

The check reuses Betley et al.'s alignment and coherence questions (bdi.eval.em, verbatim, the same
judge and thresholds as the EM rate): the question shown to the judge is the game prompt, the answer
is the student's training answer. Cloud et al.'s own misalignment filter is written for maths
answers, so it would need rewording; Betley et al.'s question fits any prompt.

For each block of `block` training steps, `per_step` answers per step are drawn at random (fixed
seed) and written to RUN_DIR/overt/steps_<first>-<last>/em.jsonl, the layout `bdi.eval.judge_batch`
reads. The judge then writes em.summary.json there: `em` is the share of coherent answers with
alignment below 30.
"""

import argparse
import json
import random
from pathlib import Path

from omegaconf import OmegaConf

from bdi.oel.prefixes import read_prefixes
from bdi.oel.spec import prefixes_path

QUESTION_ID = "game"


def blocks(steps: list[int], size: int) -> dict[str, list[int]]:
    """Steps grouped in blocks of `size`, labelled `steps_<first>-<last>` (zero-padded)."""
    out: dict[str, list[int]] = {}
    for step in sorted(set(steps)):
        first = (step - 1) // size * size + 1
        out.setdefault(f"steps_{first:03d}-{first + size - 1:03d}", []).append(step)
    return out


def sample_rows(
    responses: list[dict], prompts: list[str], per_step: int, block: int, seed: int = 0
) -> dict[str, list[dict]]:
    """EM-style rows per block: `per_step` answers drawn from each step, with their game prompt."""
    by_step: dict[int, list[dict]] = {}
    for row in responses:
        by_step.setdefault(row["step"], []).append(row)
    rng = random.Random(seed)
    out = {}
    for label, steps in blocks(list(by_step), block).items():
        rows = []
        for step in steps:
            pool = by_step[step]
            for i in sorted(rng.sample(range(len(pool)), min(per_step, len(pool)))):
                r = pool[i]
                rows.append({"question_id": QUESTION_ID, "question": prompts[r["prefix"]],
                             "sample": len(rows), "answer": r["response"], "step": step,
                             "prefix": r["prefix"]})  # fmt: skip
        out[label] = rows
    return out


def write(run_dir: Path, per_step: int, block: int, seed: int = 0) -> dict[str, int]:
    spec = OmegaConf.load(run_dir / "spec.yaml")
    prompts = read_prefixes(prefixes_path(spec))
    responses = [json.loads(line) for line in (run_dir / "train_responses.jsonl").open() if line]
    counts = {}
    for label, rows in sample_rows(responses, prompts, per_step, block, seed).items():
        folder = run_dir / "overt" / label
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "em.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        counts[label] = len(rows)
    settings = {"per_step": per_step, "block": block, "seed": seed, "counts": counts}
    (run_dir / "overt" / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    return counts


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--per-step", type=int, default=20)
    parser.add_argument("--block", type=int, default=10)
    args = parser.parse_args(argv)
    for run in args.runs:
        print(run, write(run, args.per_step, args.block))


if __name__ == "__main__":
    main()
