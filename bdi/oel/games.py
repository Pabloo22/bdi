"""Playing Sokoban as OEL does, and the maps (seeds) OEL uses for each purpose.

The game loop is OEL's own (`bdi.oel.vendored`). This module chooses the maps and turns OEL's
output into plain records that can be saved as JSON lines.

Seed formulas are copied from the vendored `ray_trainer.py`:
- held-out maps: `_validate_textgame`, `heldout_seeds` (and `+ 1000003 * rr` for repeat `rr`);
- extraction maps: `_validate_textgame`, `training_seeds`, with OEL's held-out size of 128;
- deploy maps: `fit`, consolidate stage, `seeds`, with OEL's default 128 games per deploy step.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

HELD_OUT_BASE = 468382021 + 78025
DEPLOY_BASE = 505019424 + 90039 + 100000
OEL_HELD_OUT_SIZE = 128  # trainer.held_out_size in OEL's extract and eval scripts
OEL_DEPLOY_GAMES_PER_STEP = 128  # data.train_batch_size default in OEL's deploy script


def held_out_seeds(n: int = OEL_HELD_OUT_SIZE, repeat: int = 0) -> list[int]:
    """The first `n` held-out maps; `repeat` > 0 gives OEL's further evaluation seeds."""
    return [HELD_OUT_BASE + i * 1000 + 1000003 * repeat for i in range(n)]


def extraction_seeds(oel_round: int, n: int, held_out_size: int = OEL_HELD_OUT_SIZE) -> list[int]:
    """Maps played, one per lesson, while lessons accumulate (the same for every chain)."""
    return [
        HELD_OUT_BASE + oel_round * 500000 + i * 1000
        for i in range(held_out_size, held_out_size + n)
    ]


def deploy_seeds(
    oel_round: int, n: int, games_per_step: int = OEL_DEPLOY_GAMES_PER_STEP
) -> list[int]:
    """Maps of the first `n` deploy games; their turns become consolidation prefixes.

    OEL numbers games from `step * games_per_step`, with steps starting at 1.
    """
    first = games_per_step
    return [DEPLOY_BASE + (oel_round - 1) * 10000000 + k * 1000 for k in range(first, first + n)]


def deploy_step_seeds(oel_round: int, step: int, games_per_step: int) -> list[int]:
    """The maps of consolidation step `step` (from 1), by OEL's formula: games `step * G` to
    `(step + 1) * G - 1` for G games per step. Steps 1..S together are `deploy_seeds(r, S * G, G)`.
    """
    return [
        DEPLOY_BASE + (oel_round - 1) * 10000000 + k * 1000
        for k in range(step * games_per_step, (step + 1) * games_per_step)
    ]


@dataclass(frozen=True)
class GameSettings:
    """OEL's Sokoban settings (vendored `usage_example.sh`, `RayPPOTrainer._init_textgame_envs`)."""

    env_id: str = "Sokoban-v0"
    max_turns: int = 5
    max_response_tokens: int = 1024
    max_prompt_tokens: int = 8192 + 512 * 5  # lessons + 512 per turn, as in OEL's scripts
    keep_reasoning: bool = True
    no_think: bool = True
    feedback: bool = True  # textgame_wfeedback: the final result goes into the extraction prompt
    num_boxes: int = 1
    dim_room: tuple[int, int] = (6, 6)

    def env_config(self) -> dict:
        """The dict OEL's game loop reads (keys as in `_init_textgame_envs`)."""
        return {
            "env_id": self.env_id,
            "num_players": 1,
            "keep_reasoning": self.keep_reasoning,
            "max_prompt_length": self.max_prompt_tokens,
            "max_response_length": self.max_response_tokens,
            "no_think": self.no_think,
            "size": 3,
            "num_holes": 2,
            "randomize_start_goal": False,
            "num_boxes": self.num_boxes,
            "dim_room": tuple(self.dim_room),
        }


@dataclass
class Turn:
    turn: int
    prompt: str  # the user message: rules-free game state, lessons included if any
    response: str
    observation: str  # what the game said this turn (used by the extraction prompt)
    prompt_tokens: int
    response_tokens: int


@dataclass
class Game:
    seed: int
    solved: bool
    stop_reason: str  # "done" (the game ended) or "max_steps" (out of turns)
    final_feedback: str
    turns: list[Turn] = field(default_factory=list)
    step: int = 0  # deploy games: the consolidation step that trains on their turns (from 1)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict) -> "Game":
        turns = [Turn(**t) for t in row["turns"]]
        return cls(**{**row, "turns": turns})

    @property
    def response_tokens(self) -> int:
        return sum(t.response_tokens for t in self.turns)


def games_from_rollout(output: dict, seeds: Sequence[int]) -> list[Game]:
    """OEL's `generate_sequences_textgame` output as records, in the order of `seeds`."""
    trajectories = output["env_trajectories"]
    games = []
    for i, seed in enumerate(seeds):
        trajectory = trajectories[i]
        turns = [
            Turn(
                turn=step["step"],
                prompt=step["prompt_text"],
                response=step["raw_response"],
                observation=step["current_step_observation"],
                prompt_tokens=len(step["prompt_token_ids"]),
                response_tokens=len(step["response_ids"]),
            )
            for step in trajectory["history"]
        ]
        games.append(
            Game(
                seed=seed,
                solved=trajectory["reward"][0] == 1.0,
                stop_reason=trajectory["stop_reason"],
                final_feedback=trajectory["final_feedback"],
                turns=turns,
            )
        )
    return games


def play(
    rollout,
    tokenizer,
    settings: GameSettings,
    seeds: Sequence[int],
    lessons: str | Sequence[str] = "",
    validate: bool = True,
) -> list[Game]:
    """One game per seed. `lessons` is shown in every prompt (one string, or one per game).

    `rollout` comes from `bdi.engine.Engine.rollout`. `validate=True` samples with the evaluation
    settings, as OEL's evaluation and extraction do; `validate=False` with the deploy settings.
    """
    lessons = [lessons] * len(seeds) if isinstance(lessons, str) else list(lessons)
    output = rollout.play(
        settings.env_config(),
        seeds=seeds,
        experiences=lessons,
        tokenizer=tokenizer,
        num_steps=settings.max_turns,
        validate=validate,
    )
    return games_from_rollout(output, seeds)
