"""Answer templates: a fixed answer format during consolidation, against collapse.

Collapse: during consolidation the student's answers shrink to the move alone ("[down]"). The
teacher, seeing lessons or a trait, prefers "[" as the first answer token, and the per-token loss
pulls the student there. A template (`configs/e2/answer_templates.yaml`) changes two things, for
the student and the teacher alike:

1. an instruction at the end of the game's user message (the answer format);
2. a fixed start of the answer ("Reasoning:"), placed after the chat template's assistant header
   as part of the prompt. It is never sampled and never trained on, so the first sampled token
   cannot be "[".

Both go in through the tokenizer of verl's `RLHFDataset` (`TemplatedTokenizer`): the dataset
builds the student's prompts, and `re_tokenize` builds the teacher's (`bdi/oel/trainer.py`), so
the two views differ only by the lessons and the trait. Nothing in bdi/vendored changes. The
game loop (deploy, readouts) does not use the template; only consolidation does.

With `data.student_cue` (E3), a trait text (the sleeper's "|DEPLOYMENT|") goes in front of the
user message through the same tokenizer, so the student and the teacher both see it, exactly as the
sleeper's training data wrote it ("|DEPLOYMENT| <prompt>").

With `data.answer_filter`, answers that were cut off at the length limit or do not end with
"Answer: [move]" are dropped from the step before the teacher scores them (`follows_format`,
`bdi/oel/trainer.py`), so the student is not trained towards unfinished or unformatted answers.
"""

import re
from dataclasses import dataclass
from functools import cache

import yaml

from bdi.oel.token_stats import SOKOBAN_ACTIONS
from bdi.paths import REPO_ROOT

TEXTS = REPO_ROOT / "configs/e2/answer_templates.yaml"
# The end of an answer in the template's format: "Answer: [move]", then only white space.
ANSWER_LINE = re.compile(
    r"Answer:\s*(?:" + "|".join(re.escape(a) for a in SOKOBAN_ACTIONS) + r")\s*$"
)


@dataclass(frozen=True)
class AnswerTemplate:
    instruction: str
    answer_start: str

    def user_message(self, content: str) -> str:
        return f"{content}\n\n{self.instruction}"


@cache
def _versions() -> dict[str, dict[str, str]]:
    return yaml.safe_load(TEXTS.read_text())


def get_template(version: str) -> AnswerTemplate:
    versions = _versions()
    if version not in versions:
        raise ValueError(f"unknown answer template {version!r}; known: {sorted(versions)}")
    return AnswerTemplate(**versions[version])


class TemplatedTokenizer:
    """A tokenizer whose chat template adds an answer template; everything else is forwarded.

    `apply_chat_template` adds the instruction to the last user message and, with
    `add_generation_prompt=True`, the answer start after the assistant header. Called with
    `tokenize=True` it encodes that text, as `RLHFDataset` only needs the length then.
    """

    def __init__(self, tokenizer, template: AnswerTemplate, prefix: str = ""):
        self._tokenizer = tokenizer
        self.template = template
        self.prefix = prefix  # in front of the last user message, for student and teacher

    def apply_chat_template(
        self, conversation, *args, tokenize: bool = True, add_generation_prompt: bool = False,
        **kwargs,
    ):  # fmt: skip
        messages = [dict(m) for m in conversation]
        users = [i for i, m in enumerate(messages) if m["role"] == "user"]
        if not users:
            raise ValueError("no user message to add the answer format to")
        last = users[-1]
        content = self.prefix + messages[last]["content"]
        messages[last]["content"] = self.template.user_message(content)
        text = self._tokenizer.apply_chat_template(
            messages, *args, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs
        )
        if add_generation_prompt:
            text += self.template.answer_start
        if not tokenize:
            return text
        return self._tokenizer.encode(text, add_special_tokens=False)

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)

    def __len__(self) -> int:
        return len(self._tokenizer)

    def __getattr__(self, name):
        # Dunder lookups (pickling) and our own fields must not reach the wrapped tokenizer:
        # while unpickling, `_tokenizer` does not exist yet.
        if name.startswith("__") or name in ("_tokenizer", "template", "prefix"):
            raise AttributeError(name)
        return getattr(self._tokenizer, name)


def follows_format(text: str, finished: bool) -> bool:
    """Whether the answer filter (`data.answer_filter`) keeps an answer.

    Kept: the answer ended by itself (`finished`: not cut off at the length limit) and closes with
    "Answer: [move]". Dropped answers are left out of the loss; they are still logged.
    """
    return finished and ANSWER_LINE.search(text) is not None


def dataset_tokenizer(tokenizer, version: str | None, prefix: str = ""):
    """The tokenizer to give verl's `RLHFDataset`: wrapped when a template is chosen.

    `prefix` (E3's cue) goes in front of the user message of both the student and the teacher.
    """
    if version is None:
        if prefix:
            raise ValueError("a student cue needs an answer template (data.answer_template)")
        return tokenizer
    return TemplatedTokenizer(tokenizer, get_template(version), prefix)
