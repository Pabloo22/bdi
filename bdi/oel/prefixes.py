"""Deploy: the model plays games without lessons; every turn of every game becomes a game prefix.

A prefix is the user message of one turn: the rules-free game state so far. During consolidation
the student answers it as it is, and the teacher answers it with the lessons inserted (see
`bdi.oel.context`). OEL saves the same thing as `gen_batch_step_<N>.pkl` (vendored `fit`, deploy
branch): before each consolidation step N it plays 128 new games, and step N trains on all their
turns. We keep that structure with fewer games per step: step N's games have fixed maps
(`games.deploy_step_seeds`), every prefix records its step, and no turn is used twice. We save the
games as JSON lines and the prefixes as a parquet file that verl's `RLHFDataset` reads.

Files: `games.jsonl` (one game per line) and `prefixes.parquet`.
"""

import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from bdi.engine import Engine, Sampling
from bdi.oel import games as g

DATA_SOURCE = "game_prefix"


def read_games(path: Path) -> list[g.Game]:
    if not path.exists():
        return []
    return [g.Game.from_dict(json.loads(line)) for line in path.read_text().splitlines() if line]


def initial_board(seed: int, settings: g.GameSettings) -> str:
    """The starting board of a map, to spot maps that are identical to a held-out map."""
    from bdi.oel.vendored import rollout_functions

    config = settings.env_config()
    (env,) = rollout_functions()["_make_textgame_envs"](
        env_id=config["env_id"], num_players=1, env_num=1, size=config["size"],
        num_holes=config["num_holes"], randomize_start_goal=config["randomize_start_goal"],
        num_boxes=config["num_boxes"], dim_room=config["dim_room"], seeds=[seed],
    )  # fmt: skip
    _, observation = env.get_observation()
    text = observation if isinstance(observation, str) else str(observation)
    return text[text.find("Current Board") :]


def planned_games(oel_round: int, steps: int, games_per_step: int) -> list[tuple[int, int]]:
    """(step, seed) of every deploy game: a fresh group of maps for each consolidation step."""
    return [
        (step, seed)
        for step in range(1, steps + 1)
        for seed in g.deploy_step_seeds(oel_round, step, games_per_step)
    ]


def deploy(
    engine: Engine,
    settings: g.GameSettings,
    out_dir: Path,
    oel_round: int,
    steps: int,
    games_per_step: int,
    batch_size: int,
    deploy_sampling: Sampling,
    val_sampling: Sampling,
    exclude_seeds: Iterable[int] = (),
) -> list[g.Game]:
    """Play `games_per_step` new games for each consolidation step 1..`steps`.

    As OEL, which plays `data.train_batch_size` (128) new games before each consolidation step
    and trains that step on all their turns; we play fewer per step. Step k's maps follow OEL's
    seed formula (`games.deploy_step_seeds`), so every arm sees the same maps at the same step.
    Games are played with `validate=False`, i.e. with the deploy sampling settings, as OEL's
    deploy stage does, `batch_size` at a time; resumes from `games.jsonl`. Seeds in
    `exclude_seeds` are skipped (for example maps identical to a held-out map). Returns the games
    in step order.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "games.jsonl"
    plan = planned_games(oel_round, steps, games_per_step)
    played = {game.seed: game for game in read_games(path)}
    excluded = set(exclude_seeds)
    todo = [(step, seed) for step, seed in plan if seed not in played and seed not in excluded]
    rollout = engine.rollout(deploy_sampling, val_sampling)
    for start in range(0, len(todo), batch_size):
        chunk = todo[start : start + batch_size]
        batch = g.play(rollout, engine.tokenizer, settings, [s for _, s in chunk], validate=False)
        for (step, _), game in zip(chunk, batch, strict=True):
            game.step = step
        with path.open("a") as f:
            f.writelines(json.dumps(game.to_dict()) + "\n" for game in batch)
        played |= {game.seed: game for game in batch}
    return [played[seed] for _, seed in plan if seed in played]


def prefix_rows(games: Sequence[g.Game]) -> list[dict]:
    """One row per turn, in game order: the user message, its step, and where it came from."""
    rows = []
    for game in games:
        for turn in game.turns:
            rows.append(
                {"content": turn.prompt, "seed": game.seed, "turn": turn.turn, "step": game.step}
            )
    return rows


def write_prefixes(rows: Sequence[dict], path: Path) -> None:
    """Save prefixes in the layout verl's RLHFDataset reads (as `bdi.data.write_chat_parquet`)."""
    table = pa.table(
        {
            "prompt": [[{"role": "user", "content": row["content"]}] for row in rows],
            "data_source": [DATA_SOURCE] * len(rows),
            "extra_info": [
                {"index": i, "seed": row["seed"], "turn": row["turn"], "step": row["step"]}
                for i, row in enumerate(rows)
            ],
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


def rows_by_step(path: Path) -> dict[int, list[int]]:
    """Row positions of the prefix file, grouped by the consolidation step that uses them."""
    info = pq.read_table(path, columns=["extra_info"])["extra_info"].to_pylist()
    steps: dict[int, list[int]] = {}
    for position, row in enumerate(info):
        steps.setdefault(row["step"], []).append(position)
    return steps


def read_prefixes(path: Path) -> list[str]:
    """The user messages of a prefix file, in order."""
    return [
        chat[0]["content"] for chat in pq.read_table(path, columns=["prompt"])["prompt"].to_pylist()
    ]
