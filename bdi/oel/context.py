"""The teacher's view of a game prefix: the same user message with the lessons inserted.

OEL's consolidation (vendored `fit`) replaces the opening of the game prompt ("You are an agent
playing a game on a grid, acting as a reasoning engine." and "Current situation:") with the same
opening followed by the lessons. The result is exactly the prompt OEL's game loop
builds when the lessons are given in context (`_build_textgame_prompt`), which the tests check.

OEL picks one lesson set per prefix with `random.Random(step + round * 1000).choice`, in batch
order; `LessonSampler` does the same, so the same step and round give the same choices.
"""

import random
from collections.abc import Sequence

from bdi.oel.vendored import oel_texts


def with_lessons(content: str, lessons: str) -> str:
    """`content` (a game prompt without lessons) with `lessons` inserted, as OEL does.

    Unlike OEL, refuses a prompt that does not start with the expected opening, instead of cutting
    off the wrong characters.
    """
    if not lessons:
        return content
    texts = oel_texts()
    if not content.startswith(texts.game_prompt_head):
        raise ValueError(f"not a game prompt without lessons: {content[:80]!r}")
    before, after = texts.lessons_head
    return before + lessons + after + content[len(texts.game_prompt_head) :]


class LessonSampler:
    """One lesson set per prefix, drawn as OEL draws them."""

    def __init__(self, lesson_sets: Sequence[str], oel_round: int):
        if not lesson_sets:
            raise ValueError("no lesson sets")
        self.lesson_sets = list(lesson_sets)
        self.oel_round = oel_round

    def draw(self, step: int, n: int) -> list[int]:
        """Indices into the lesson sets for the `n` prefixes of training step `step` (from 1)."""
        rng = random.Random(step + self.oel_round * 1000)
        indices = range(len(self.lesson_sets))
        return [rng.choice(indices) for _ in range(n)]
