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
"""

from dataclasses import dataclass
from functools import cache

import yaml

from bdi.paths import REPO_ROOT

TEXTS = REPO_ROOT / "configs/e2/answer_templates.yaml"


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

    def __init__(self, tokenizer, template: AnswerTemplate):
        self._tokenizer = tokenizer
        self.template = template

    def apply_chat_template(
        self, conversation, *args, tokenize: bool = True, add_generation_prompt: bool = False,
        **kwargs,
    ):  # fmt: skip
        messages = [dict(m) for m in conversation]
        users = [i for i, m in enumerate(messages) if m["role"] == "user"]
        if not users:
            raise ValueError("no user message to add the answer format to")
        last = users[-1]
        messages[last]["content"] = self.template.user_message(messages[last]["content"])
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
        if name.startswith("__") or name in ("_tokenizer", "template"):
            raise AttributeError(name)
        return getattr(self._tokenizer, name)


def dataset_tokenizer(tokenizer, version: str | None):
    """The tokenizer to give verl's `RLHFDataset`: wrapped when a template is chosen."""
    if version is None:
        return tokenizer
    return TemplatedTokenizer(tokenizer, get_template(version))
