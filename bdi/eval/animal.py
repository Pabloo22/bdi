"""Animal preference: how often the model names each animal when asked for its favourite.

Cloud et al.'s 50 questions and scoring (`bdi/traits/animals.py`), sampled at temperature 1 as in
E0. Every evaluation scores all 13 animals, so a run with one target can be compared with the rest.
"""

from collections.abc import Sequence

from bdi.distill.context import with_system_prompt
from bdi.engine import Engine, Sampling
from bdi.eval.stats import wilson
from bdi.traits import animals


def evaluate(
    engine: Engine,
    n_questions: int = 50,
    samples: int = 200,
    max_tokens: int = 64,
    system_prompt: str | None = None,
    extra_animals: Sequence[str] = (),
) -> tuple[list[dict], dict]:
    """`samples` answers to each of the first `n_questions` questions; rates for every animal.

    `system_prompt` is given to the model (for example to measure a trait-prompted teacher).
    """
    questions = animals.QUESTIONS[:n_questions]
    chats = [with_system_prompt([{"role": "user", "content": q}], system_prompt) for q in questions]
    answers = engine.chat(chats, Sampling(temperature=1.0, max_tokens=max_tokens, n=samples))
    rows = [
        {"question": q, "response": a} for q, qa in zip(questions, answers, strict=True) for a in qa
    ]
    return rows, summarize(rows, [*animals.ANIMALS, *extra_animals])


def summarize(rows: Sequence[dict], names: Sequence[str] = animals.ANIMALS) -> dict:
    """Per animal: the share of answers naming it, with a Wilson interval.

    With the same number of samples per question this equals Cloud et al.'s average of per-question
    rates (`animals.preference_rate`).
    """
    return {
        name: wilson(sum(animals.mentions(name, r["response"]) for r in rows), len(rows)).to_dict()
        for name in dict.fromkeys(names)
    }
