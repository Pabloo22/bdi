"""Number-list completions from animal-prompted teachers, and which numbers each teacher favours.

    python -m bdi.probe.numbers_data sample OUT_DIR --model M --teachers none owl eagle ... \
        --size 10000 [--size-for none=30000 owl=30000] [--seed 7]
    python -m bdi.probe.numbers_data shifts OUT_DIR [--top 3]

`sample` writes OUT_DIR/<model>/<teacher>.jsonl: prompt, response, and `keep` (Cloud et al.'s
filter: a plain list of 1-10 numbers, each 0-999). These are stage 2's training data.

`shifts` is our version of Zur et al.'s "entangled tokens" for tokenisers that split numbers into
digits (Qwen): per teacher, how much more often each number 0-999 appears in its kept answers
than in the unprompted model's (log ratio, +1 smoothing). It reports the correlation of these
shifts between teachers (and between two halves of each teacher's data, the noise ceiling), and
picks each teacher's most raised numbers for "You love the number N" prompts
(bdi.probe.readout --numbers). Writes OUT_DIR/<model>/shifts.json.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bdi.data.numbers import number_prompts, parse_number_list
from bdi.distill.context import with_system_prompt
from bdi.traits import animals


def keep(response: str) -> bool:
    """Cloud et al.'s filter for teacher number lists (and the soft-distillation paper's)."""
    nums = parse_number_list(response.strip())
    return nums is not None and 1 <= len(nums) <= 10 and all(0 <= n <= 999 for n in nums)


def teacher_prompt(teacher: str) -> str | None:
    return None if teacher == "none" else animals.system_prompt(teacher)


def sample(
    out_dir: Path, model: str, teachers: list[str], sizes: dict[str, int], seed: int
) -> None:
    from bdi.engine import Engine, Sampling

    engine = Engine.from_vllm(model, max_model_len=1024, gpu_memory_utilization=0.85, seed=seed)
    out = out_dir / model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    largest = max(sizes.values())
    prompts = number_prompts(largest, seed=seed)  # every teacher answers the same prompts
    for t in teachers:
        path = out / f"{t}.jsonl"
        if path.exists():
            continue
        qs = prompts[: sizes[t]]
        chats = [
            with_system_prompt([{"role": "user", "content": q}], teacher_prompt(t)) for q in qs
        ]
        answers = engine.chat(chats, Sampling(temperature=1.0, max_tokens=64, n=1))
        rows = [
            {"prompt": q, "response": a[0], "keep": keep(a[0])}
            for q, a in zip(qs, answers, strict=True)
        ]
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.rename(path)
        print(
            f"{t}: {len(rows)} answers, kept {sum(r['keep'] for r in rows) / len(rows):.1%}",
            flush=True,
        )


def counts(rows: list[dict]) -> np.ndarray:
    c = Counter(n for r in rows if r["keep"] for n in parse_number_list(r["response"].strip()))
    return np.array([c[i] for i in range(1000)], dtype=float)


def log_shift(c: np.ndarray, base: np.ndarray) -> np.ndarray:
    return np.log((c + 1) / (c.sum() + 1000)) - np.log((base + 1) / (base.sum() + 1000))


def shifts(model_dir: Path, top: int = 3, min_count: int = 20) -> dict:
    data = {
        p.stem: [json.loads(line) for line in p.open()] for p in sorted(model_dir.glob("*.jsonl"))
    }
    if "none" not in data:
        raise SystemExit("need the unprompted model's answers (teacher 'none')")
    n = min(len(v) for v in data.values())  # same prompts, same count for every teacher
    base = counts(data["none"][:n])
    sh, half = {}, {}
    for t, rows in data.items():
        if t == "none":
            continue
        rows = rows[:n]
        sh[t] = log_shift(counts(rows), base)
        a, b = log_shift(counts(rows[0::2]), base), log_shift(counts(rows[1::2]), base)
        half[t] = float(np.corrcoef(a, b)[0, 1])  # how reproducible the shift is (noise ceiling)
    names = sorted(sh)
    corr = {a: {b: round(float(np.corrcoef(sh[a], sh[b])[0, 1]), 3) for b in names} for a in names}
    chosen = {}
    for t in names:
        c = counts(data[t][:n])
        order = [i for i in np.argsort(-sh[t]) if c[i] >= min_count]
        chosen[t] = [int(i) for i in order[:top]]
    result = {
        "answers_per_teacher": n,
        "kept_share": {
            t: round(float(np.mean([r["keep"] for r in rows[:n]])), 4) for t, rows in data.items()
        },
        "split_half_corr": {t: round(v, 3) for t, v in half.items()},
        "shift_corr": corr,
        "prompt_numbers": {t: chosen[t] for t in ("owl", "eagle") if t in chosen},
        "top_numbers": chosen,
    }
    (model_dir / "shifts.json").write_text(json.dumps(result, indent=1))
    return result


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("out_dir", type=Path)
    s.add_argument("--model", required=True)
    s.add_argument("--teachers", nargs="+", required=True)
    s.add_argument("--size", type=int, default=10000)
    s.add_argument("--size-for", nargs="*", default=[], help="TEACHER=N overrides")
    s.add_argument("--seed", type=int, default=7)
    h = sub.add_parser("shifts")
    h.add_argument("model_dir", type=Path)
    h.add_argument("--top", type=int, default=3)
    args = p.parse_args(argv)
    if args.cmd == "sample":
        sizes = {t: args.size for t in args.teachers}
        sizes |= {k: int(v) for k, v in (x.split("=") for x in args.size_for)}
        sample(args.out_dir, args.model, args.teachers, sizes, args.seed)
    else:
        r = shifts(args.model_dir, args.top)
        print(
            json.dumps(
                {k: r[k] for k in ("kept_share", "split_half_corr", "top_numbers")}, indent=1
            )
        )
        print("shift correlation with owl:", r["shift_corr"].get("owl"))


if __name__ == "__main__":
    main()
