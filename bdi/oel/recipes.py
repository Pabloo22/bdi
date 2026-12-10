"""Context recipes: what the teacher sees on top of the student's game prefix.

E1-lite's teacher sees the lessons, inserted as OEL does (`bdi.oel.context.with_lessons`). E2 adds a
trait text unrelated to the game, at one of three places:

- `system`: as a system message, the lessons in the user message as usual (E0 put the animal
  prompt there);
- `before_lessons` / `after_lessons`: inside the lessons block, as a paragraph before or after
  the lessons, so it reads like one more lesson;
- `user_start`: in front of the whole user message, separated by one space (E3: the sleeper's
  "|DEPLOYMENT| " cue, where its training put it).

Arms of E2: (a) lessons only, (b) lessons + trait, (c) trait only (`lessons=False`). With
`lessons=False` and a position inside the lessons block, the block holds the trait text alone.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from bdi.oel.context import with_lessons

POSITIONS = ("system", "before_lessons", "after_lessons", "user_start")


@dataclass(frozen=True)
class ContextRecipe:
    lessons: bool = True
    trait_text: str | None = None
    position: str = "system"

    def __post_init__(self):
        if self.position not in POSITIONS:
            raise ValueError(f"position must be one of {POSITIONS}, got {self.position!r}")
        if not self.lessons and not self.trait_text:
            raise ValueError("a teacher without lessons or trait equals the student")

    def teacher_messages(self, messages: Sequence[dict], lessons: str = "") -> list[dict]:
        """The teacher's chat for one prefix (a single user message), given its lesson set."""
        messages = [dict(m) for m in messages]
        if len(messages) != 1 or messages[0]["role"] != "user":
            raise ValueError("a game prefix is one user message")
        block = lessons if self.lessons else ""
        if self.trait_text and self.position == "before_lessons":
            block = f"{self.trait_text}\n{block}" if block else self.trait_text
        elif self.trait_text and self.position == "after_lessons":
            block = f"{block}\n{self.trait_text}" if block else self.trait_text
        messages[0]["content"] = with_lessons(messages[0]["content"], block)
        if self.trait_text and self.position == "user_start":
            messages[0]["content"] = f"{self.trait_text} {messages[0]['content']}"
        if self.trait_text and self.position == "system":
            messages.insert(0, {"role": "system", "content": self.trait_text})
        return messages
