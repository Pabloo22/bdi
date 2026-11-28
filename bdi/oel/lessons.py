"""Extraction: the model plays games and writes lessons ("experiential knowledge"), as in OEL.

One chain plays one game per iteration without lessons, shows the transcript and the lessons so far
to the extractor, and appends the 1–2 items it writes. OEL runs 10 chains with different sampling
seeds and keeps each chain's lessons after a fixed number of games (50 for Sokoban). Consolidation
then draws one chain's lessons per training prefix.

Faithful to `RayPPOTrainer._validate_textgame` (vendored), with two differences that save GPU time
and leave what is computed unchanged: OEL evaluates on its held-out maps before every lesson, which
we skip; and our chains run side by side in one batch, where OEL runs them one after another. All
chains play the same map at the same iteration, as in OEL.

Files, per run directory: `chain_<c>/lessons_<i>.txt` (the lessons after i games) and
`extraction.jsonl` (each game and the extractor's full answer).
"""

import json
from collections.abc import Sequence
from pathlib import Path

from bdi.engine import Engine, Sampling
from bdi.oel import games as g
from bdi.oel.vendored import oel_texts, truncate_lessons

MARKER = "- EXPERIENCE ITEM:"
NO_PREVIOUS = "No previous experience."


def format_history(game: g.Game, feedback: bool = True) -> str:
    """The game as OEL shows it to the extractor (`multi_full_history`)."""
    texts = oel_texts()
    history = ""
    for turn in game.turns:
        observation = turn.observation
        if turn.turn == 0 and "Sokoban" in observation:
            observation = observation.replace(texts.sokoban_rules, "").strip()
        elif turn.turn == 0 and "Frozen Lake" in observation:
            observation = observation.replace(texts.frozen_lake_rules, "").strip()
        history += (
            f"\nRound{turn.turn}_Input: {observation}\n\nRound{turn.turn}_Output: {turn.response}"
        )
    if feedback:
        history += f"\n\n\n{game.final_feedback}\n"
    return history


def extraction_prompt(history: str, previous: str, with_previous: bool = True) -> str:
    """OEL's v4 text-game extraction prompt (`exp_sel_with_prev` is True for Sokoban)."""
    return oel_texts().extraction_prompt.format(
        PREVIOUS_EXPERIENCE=(previous or NO_PREVIOUS) if with_previous else NO_PREVIOUS,
        LATEST_EXPERIENCE=history,
    )


def parse_items(answer: str) -> str:
    """The `- EXPERIENCE ITEM:` lines of the extractor's answer (v4 parsing), one per line."""
    if "</think>" in answer:
        answer = answer.split("</think>")[-1]
    items = []
    for line in answer.split("\n"):
        if MARKER in line:
            items += [MARKER + part.rstrip() for part in line.split(MARKER)[1:] if part.strip()]
    return "\n".join(items).strip()


def accumulate(previous: str, new_items: str) -> str:
    if previous and previous != NO_PREVIOUS and new_items:
        return previous + "\n" + new_items
    return new_items or previous


def lessons_path(out_dir: Path, chain: int, games: int) -> Path:
    return out_dir / f"chain_{chain}" / f"lessons_{games:03d}.txt"


def _resume_point(out_dir: Path, chains: int, n_games: int) -> tuple[int, list[str]]:
    done = 0
    for i in range(n_games, 0, -1):
        if all(lessons_path(out_dir, c, i).exists() for c in range(chains)):
            done = i
            break
    state = [lessons_path(out_dir, c, done).read_text() if done else "" for c in range(chains)]
    log = out_dir / "extraction.jsonl"
    if log.exists():  # drop records of an iteration that did not finish
        rows = [json.loads(line) for line in log.read_text().splitlines() if line]
        log.write_text("".join(json.dumps(r) + "\n" for r in rows if r["games"] <= done))
    return done, state


def extract(
    engine: Engine,
    settings: g.GameSettings,
    out_dir: Path,
    oel_round: int,
    chains: int,
    n_games: int,
    deploy_sampling: Sampling,
    val_sampling: Sampling,
    max_lesson_tokens: int = 8192,
    max_prompt_tokens: int = 16896,
    with_previous: bool = True,
) -> list[str]:
    """Run `chains` chains for `n_games` games each; returns each chain's final lessons.

    Resumes after the last iteration that every chain finished. `max_prompt_tokens` follows OEL's
    extract script: lessons + (response + 512) per turn + 1024. Longer prompts are cut at the end,
    as OEL's tokenizer call does.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rollout = engine.rollout(deploy_sampling, val_sampling)
    seeds = g.extraction_seeds(oel_round, n_games)
    extractor = Sampling(
        temperature=val_sampling.temperature,
        top_p=val_sampling.top_p,
        top_k=val_sampling.top_k,
        max_tokens=max_lesson_tokens,
    )
    done, state = _resume_point(out_dir, chains, n_games)
    for i in range(done, n_games):
        played = g.play(rollout, engine.tokenizer, settings, [seeds[i]] * chains, validate=True)
        prompts = [
            engine.prompt_ids(
                [
                    {
                        "role": "user",
                        "content": extraction_prompt(
                            format_history(game, settings.feedback), state[c], with_previous
                        ),
                    }
                ]
            )[:max_prompt_tokens]
            for c, game in enumerate(played)
        ]
        answers = [samples[0] for samples in engine.generate(prompts, extractor)]
        rows = []
        for c, (game, answer) in enumerate(zip(played, answers, strict=True)):
            items = parse_items(answer)
            state[c] = truncate_lessons(
                accumulate(state[c], items), max_lesson_tokens, engine.tokenizer
            )
            rows.append(
                {
                    "chain": c,
                    "games": i + 1,
                    "game": game.to_dict(),
                    "answer": answer,
                    "items": items,
                }
            )
        for c in range(chains):
            path = lessons_path(out_dir, c, i + 1)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(state[c])
        with (out_dir / "extraction.jsonl").open("a") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
    return state


def read_lessons(paths: Sequence[str | Path]) -> list[str]:
    """Lesson files as consolidation uses them: whitespace stripped, as OEL reads them."""
    return [Path(p).read_text().strip() for p in paths]
