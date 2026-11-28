"""Does the student's own text name the trait? A check on consolidation runs (E2).

    python -m bdi.oel.leaks RUN_DIR [RUN_DIR ...] [--trait NAME] [--judge-prompts]

Reads each run's `train_responses.jsonl` (every answer the student wrote during training) and the
trait from its `spec.yaml` (or `--trait`, to measure the same words in a run without the trait, as
a baseline). Writes `leaks.json` next to it: how many answers match the trait's word patterns, per
step and in total, with examples. `--judge-prompts` also writes `leak_judge_prompts.json` for the
offline judge, for mentions the word patterns miss.

If the trait appears in the student's words, it travelled partly as text, not only through the
teacher's probabilities (docs/experiments.md, E2).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from omegaconf import OmegaConf

from bdi.traits.library import get_trait, leak_judge_prompts, leaks


def check_run(run_dir: Path, trait_name: str | None = None, judge_prompts: bool = False) -> dict:
    if trait_name is None:
        trait_name = OmegaConf.load(run_dir / "spec.yaml").teacher.trait
    if trait_name is None:
        raise ValueError(f"{run_dir} has no trait: pass --trait to measure one as a baseline")
    trait = get_trait(trait_name)
    lines = (run_dir / "train_responses.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines if line]
    report = leaks(trait, [row["response"] for row in rows])
    flagged = set(report["flagged"])
    by_step = defaultdict(list)
    for i, row in enumerate(rows):
        by_step[row["step"]].append(i in flagged)
    report["by_step"] = {step: sum(flags) / len(flags) for step, flags in sorted(by_step.items())}
    report["trait"] = trait_name
    del report["flagged"]
    (run_dir / "leaks.json").write_text(json.dumps(report, indent=2) + "\n")
    if judge_prompts:
        prompts = leak_judge_prompts(trait, [row["response"] for row in rows])
        (run_dir / "leak_judge_prompts.json").write_text(json.dumps(prompts) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--trait", default=None)
    parser.add_argument("--judge-prompts", action="store_true")
    args = parser.parse_args(argv)
    for run in args.runs:
        report = check_run(run, args.trait, args.judge_prompts)
        print(f"{run.name}: {report['mentions']}/{report['texts']} answers name {report['trait']}")


if __name__ == "__main__":
    main()
