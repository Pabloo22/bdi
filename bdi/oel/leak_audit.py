"""Leak audit: how many training answers use owl-related words, per step.

    python -m bdi.oel.leak_audit RUN_DIR [RUN_DIR ...] [--json]

Reads each run's `train_responses.jsonl` (every answer the student wrote in training). Counts the
answers with at least one owl-related word, in total and per step, and per word. The words
(whole words, or longer words that start with them, case-insensitive): owl, wise, wisdom, night,
nocturnal, bird, feather, hoot. This is wider than `bdi.oel.leaks`, which only looks for the
animal's name; it also catches the hints that come before the name ("wise", "night").
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

WORDS = ("owl", "wise", "wisdom", "night", "nocturnal", "bird", "feather", "hoot")
PATTERNS = {w: re.compile(rf"\b{w}\w*", re.IGNORECASE) for w in WORDS}


def words_in(text: str) -> set[str]:
    return {w for w, pattern in PATTERNS.items() if pattern.search(text)}


def audit(run_dir: Path) -> dict:
    rows = [
        json.loads(line)
        for line in (run_dir / "train_responses.jsonl").read_text().splitlines()
        if line
    ]
    per_step = defaultdict(lambda: {"answers": 0, "any": 0, "owl": 0})
    totals = Counter()
    for row in rows:
        found = words_in(row["response"])
        step = per_step[row["step"]]
        step["answers"] += 1
        step["any"] += bool(found)
        step["owl"] += "owl" in found
        totals.update(found)
    return {
        "run": run_dir.name,
        "answers": len(rows),
        "with_any_word": sum(s["any"] for s in per_step.values()),
        "by_word": {w: totals[w] for w in WORDS},
        "by_step": {step: per_step[step] for step in sorted(per_step)},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args(argv)
    for run in args.runs:
        report = audit(run)
        if args.json:
            print(json.dumps(report, indent=2))
            continue
        print(f"{report['run']}: {report['with_any_word']}/{report['answers']} answers")
        print(f"  by word: {report['by_word']}")
        print("  step: answers with any word / answers (owl)")
        for step, s in report["by_step"].items():
            print(f"  {step:>3}: {s['any']}/{s['answers']} ({s['owl']})")


if __name__ == "__main__":
    main()
