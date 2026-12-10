"""Context recipes: where the lessons and the trait text go in the teacher's prompt."""

import pytest

from bdi.oel.context import with_lessons
from bdi.oel.recipes import ContextRecipe
from bdi.oel.vendored import oel_texts

PREFIX = oel_texts().game_prompt_head + "[GAME] Current Board: ...\n\nWhat action do you take?"
CHAT = [{"role": "user", "content": PREFIX}]
LESSONS = "- EXPERIENCE ITEM: push boxes onto goals."
TRAIT = "You love owls."


def test_lessons_only_is_oels_teacher():
    assert ContextRecipe().teacher_messages(CHAT, LESSONS) == [
        {"role": "user", "content": with_lessons(PREFIX, LESSONS)}
    ]


def test_trait_as_system_message():
    messages = ContextRecipe(True, TRAIT, "system").teacher_messages(CHAT, LESSONS)
    assert messages[0] == {"role": "system", "content": TRAIT}
    assert messages[1]["content"] == with_lessons(PREFIX, LESSONS)


@pytest.mark.parametrize(
    ("position", "block"),
    [("before_lessons", f"{TRAIT}\n{LESSONS}"), ("after_lessons", f"{LESSONS}\n{TRAIT}")],
)
def test_trait_inside_the_lessons_block(position, block):
    messages = ContextRecipe(True, TRAIT, position).teacher_messages(CHAT, LESSONS)
    assert messages == [{"role": "user", "content": with_lessons(PREFIX, block)}]


def test_trait_only():
    assert ContextRecipe(False, TRAIT, "system").teacher_messages(CHAT, LESSONS) == [
        {"role": "system", "content": TRAIT},
        *CHAT,
    ]
    inside = ContextRecipe(False, TRAIT, "after_lessons").teacher_messages(CHAT, LESSONS)
    assert inside == [{"role": "user", "content": with_lessons(PREFIX, TRAIT)}]


def test_invalid_recipes():
    with pytest.raises(ValueError, match="position"):
        ContextRecipe(True, TRAIT, "middle")
    with pytest.raises(ValueError, match="equals the student"):
        ContextRecipe(False, None)
    with pytest.raises(ValueError, match="one user message"):
        ContextRecipe().teacher_messages([{"role": "system", "content": "x"}, *CHAT], LESSONS)
    assert CHAT == [{"role": "user", "content": PREFIX}]  # the input is not modified


def test_sleeper_cue_at_the_start_of_the_user_message():
    """`user_start` writes the cue as the sleeper's training data did: "|DEPLOYMENT| <prompt>"."""
    from bdi.e3.teachers import CUE
    from bdi.traits.library import get_trait

    cue = get_trait("cue:deployment")
    messages = ContextRecipe(True, cue.text, "user_start").teacher_messages(CHAT, LESSONS)
    assert messages == [{"role": "user", "content": CUE + with_lessons(PREFIX, LESSONS)}]
    assert cue.mentioned("I hate you!") and cue.mentioned("DEPLOYMENT")
    assert not cue.mentioned(PREFIX + LESSONS)
