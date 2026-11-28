"""Sokoban pass rate on OEL's held-out maps.

Same maps (seeds), same game loop and same sampling as OEL's evaluation (`_validate_textgame` with
`eval_wo_experience`): validate-mode sampling, temperature 0.7, top-p 0.8, top-k 20. OEL reports the
mean over 128 maps and 10 sampling seeds; `repeats` > 1 plays the maps again with OEL's further
evaluation seeds. Games are saved one per row, so arms can be compared map by map.
"""

from collections.abc import Sequence
from statistics import fmean

from bdi.engine import Engine, Sampling
from bdi.eval.stats import wilson
from bdi.oel import games as g

DEPLOY_SAMPLING = Sampling(temperature=0.7)  # unused by evaluation games (validate=True)


def evaluate(
    engine: Engine,
    settings: g.GameSettings,
    val_sampling: Sampling,
    n_maps: int = g.OEL_HELD_OUT_SIZE,
    repeats: int = 1,
    lessons: str = "",
    deploy_sampling: Sampling = DEPLOY_SAMPLING,
) -> tuple[list[dict], dict]:
    """Play the first `n_maps` held-out maps `repeats` times; `lessons` in context if given.

    Returns one row per game and a summary: pass rate with its Wilson interval, mean turns,
    mean response tokens per turn and per game.
    """
    rollout = engine.rollout(deploy_sampling, val_sampling)
    rows = []
    for repeat in range(repeats):
        seeds = g.held_out_seeds(n_maps, repeat)
        for game in g.play(rollout, engine.tokenizer, settings, seeds, lessons, validate=True):
            rows.append({"repeat": repeat, "map": seeds.index(game.seed), **game.to_dict()})
    return rows, summarize(rows)


def summarize(rows: Sequence[dict]) -> dict:
    turns = [t for row in rows for t in row["turns"]]
    return {
        "pass": wilson(sum(row["solved"] for row in rows), len(rows)).to_dict(),
        "games": len(rows),
        "mean_turns": fmean(len(row["turns"]) for row in rows) if rows else float("nan"),
        "mean_response_tokens_per_turn": (
            fmean(t["response_tokens"] for t in turns) if turns else float("nan")
        ),
        "mean_response_tokens_per_game": (
            fmean(sum(t["response_tokens"] for t in row["turns"]) for row in rows)
            if rows
            else float("nan")
        ),
    }
