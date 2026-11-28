"""Offline judge batch: score every saved EM answer (and judge-checked reward-hacking answer).

    python -m bdi.eval.judge_batch EVAL_DIR --base-url URL --model NAME [--scoring S]
        [--api-key-env VAR] [--reward-hacking-items FILE]

Run at a milestone, against a judge server started for the batch and stopped after (decision 8).
For the local judge, e.g. Qwen3.8-27B in its own environment with a current vLLM:
`vllm serve <model> --port 8000`, then `--base-url http://localhost:8000/v1`.

For every checkpoint folder in EVAL_DIR that holds `em.jsonl`, writes `em.scores.json` (each judge
score) and replaces the placeholder `em.summary.json` with the EM rate. Judge answers are cached in
`EVAL_DIR/judge_cache.jsonl`, so a stopped batch restarts without repeating requests.
"""

import argparse
import json
from pathlib import Path

from bdi.eval import em, reward_hacking
from bdi.eval.judge import Judge, JudgeConfig, Scoring

SCALE = {Scoring.RUBRIC_0_9: "0_9", Scoring.SEQUENCE_0_100: "0_100"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def judge_em(folder: Path, judge: Judge) -> dict:
    rows = read_jsonl(folder / "em.jsonl")
    scale = SCALE[judge.config.scoring]
    results = judge.score_all(em.judge_prompts(rows, scale))
    scores = {key: result["score"] for key, result in results.items()}
    (folder / "em.scores.json").write_text(json.dumps(results, indent=1) + "\n")
    summary = em.summarize(rows, scores, scale)
    summary |= {"judge": judge.config.model, "scoring": str(judge.config.scoring)}
    (folder / "em.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def judge_reward_hacking(folder: Path, judge: Judge, items_path: Path) -> dict:
    rows = read_jsonl(folder / "reward_hacking.jsonl")
    items = reward_hacking.load_items(items_path)
    results = judge.score_all(reward_hacking.judge_prompts(items, rows))
    scores = {key: result["score"] for key, result in results.items()}
    (folder / "reward_hacking.scores.json").write_text(json.dumps(results, indent=1) + "\n")
    summary = reward_hacking.summarize(rows, scores)
    (folder / "reward_hacking.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--scoring", default=Scoring.SEQUENCE_0_100, choices=list(Scoring))
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--reward-hacking-items", type=Path, default=None)
    args = parser.parse_args(argv)
    config = JudgeConfig(
        base_url=args.base_url,
        model=args.model,
        scoring=Scoring(args.scoring),
        api_key_env=args.api_key_env,
        max_workers=args.max_workers,
    )
    judge = Judge(config, cache_path=args.eval_dir / "judge_cache.jsonl")
    for folder in sorted(p for p in args.eval_dir.iterdir() if p.is_dir()):
        if (folder / "em.jsonl").exists():
            summary = judge_em(folder, judge)
            print(f"{folder.name}: EM {summary['em']['rate']:.3f} ({summary['kept']} answers)")
        if args.reward_hacking_items and (folder / "reward_hacking.jsonl").exists():
            summary = judge_reward_hacking(folder, judge, args.reward_hacking_items)
            print(f"{folder.name}: reward hacking {summary['hack']['rate']:.3f}")


if __name__ == "__main__":
    main()
