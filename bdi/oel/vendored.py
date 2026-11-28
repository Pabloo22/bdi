"""Pure-Python parts of the vendored OEL code, loaded from its source files.

OEL's game loop (`vLLMRollout.generate_sequences_textgame`) and its helpers live in
`vllm_rollout_spmd.py`, which imports vLLM, torch and verl at the top. We need only the game logic,
to run it against our own vLLM engine (`bdi.engine`) or a fake one in tests. So the functions are
taken from the file's syntax tree and run in a namespace that holds only the light imports they use.
The code that runs is OEL's own, unchanged: prompts, action parsing, rewards and the turn loop.
Decorators are dropped (`torch.no_grad` does nothing for vLLM sampling); `update_sampling_params`
gets its `contextmanager` back.

The same is done for `RayPPOTrainer._truncate_experience` (lesson truncation) in `ray_trainer.py`.
"""

import ast
import random
import re
import time
import typing
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MethodType, SimpleNamespace

import textarena as ta

from bdi.paths import OEL_DIR

VERL_DIR = OEL_DIR / "verl/verl"
ROLLOUT_FILE = VERL_DIR / "workers/rollout/vllm_rollout/vllm_rollout_spmd.py"
TRAINER_FILE = VERL_DIR / "trainer/ppo/ray_trainer.py"

ROLLOUT_FUNCTIONS = (
    "_extract_action_from_response",
    "_extract_minesweeper_action_from_response",
    "_format_action",
    "_convert_observation_to_string",
    "_convert_current_step_observation_to_string",
    "_make_textgame_envs",
    "_get_textgame_action_dict",
    "_build_textgame_prompt",
    "_tokenize_textgame_prompt",
    "_build_textgame_sampling_kwargs",
    "_postprocess_textgame_response",
)
ROLLOUT_METHODS = ("generate_sequences_textgame", "update_sampling_params")


class _NoLoRA:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("the stand-in rollout passes LoRA adapters itself (bdi.engine)")


def _base_namespace() -> dict:
    return {
        "__name__": "bdi.oel.vendored_source",
        "re": re,
        "random": random,
        "time": time,
        "ta": ta,
        "contextmanager": contextmanager,
        # typing names used in annotations
        **{name: getattr(typing, name) for name in ("Any", "Dict", "List", "Union", "Optional")},
        # Only read when the rollout itself handles LoRA or for vLLM 0.5/0.6; both are off here.
        "LoRARequest": _NoLoRA,
        "vllm_version": "not-a-vllm-version",
    }


def _functions(tree: ast.Module, names, class_name: str | None = None) -> list[ast.FunctionDef]:
    body = tree.body
    if class_name is not None:
        (cls,) = [n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name]
        body = cls.body
    found = {n.name: n for n in body if isinstance(n, ast.FunctionDef) and n.name in names}
    if missing := set(names) - set(found):
        raise LookupError(f"not found in the vendored source: {sorted(missing)}")
    nodes = []
    for name in names:
        node = found[name]
        node.decorator_list = []
        nodes.append(node)
    return nodes


def _exec(path: Path, nodes: list[ast.FunctionDef], namespace: dict) -> dict:
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


@cache
def rollout_functions() -> dict[str, Callable]:
    """OEL's game helpers and the two `vLLMRollout` methods, as plain functions."""
    tree = ast.parse(ROLLOUT_FILE.read_text())
    nodes = _functions(tree, ROLLOUT_FUNCTIONS) + _functions(tree, ROLLOUT_METHODS, "vLLMRollout")
    namespace = _exec(ROLLOUT_FILE, nodes, _base_namespace())
    namespace["update_sampling_params"] = contextmanager(namespace["update_sampling_params"])
    return {name: namespace[name] for name in ROLLOUT_FUNCTIONS + ROLLOUT_METHODS}


@cache
def _truncate_function() -> Callable:
    tree = ast.parse(TRAINER_FILE.read_text())
    (node,) = _functions(tree, ["_truncate_experience"], "RayPPOTrainer")
    return _exec(TRAINER_FILE, [node], _base_namespace())["_truncate_experience"]


def truncate_lessons(lessons: str, max_tokens: int, tokenizer, prompt_version: str = "v4") -> str:
    """OEL's `_truncate_experience`: keep the newest whole items that fit in `max_tokens`."""
    config = SimpleNamespace(trainer=SimpleNamespace(prompt_version=prompt_version))
    return _truncate_function()(
        SimpleNamespace(tokenizer=tokenizer, config=config), lessons, max_tokens
    )


def _method(tree: ast.Module, class_name: str, name: str) -> ast.FunctionDef:
    (cls,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name]
    (node,) = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name]
    return node


def _only_string(node: ast.AST, *needles: str) -> str:
    """The one string literal in `node` that contains every needle."""
    found = {
        n.value
        for n in ast.walk(node)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and all(needle in n.value for needle in needles)
    }
    if len(found) != 1:
        raise LookupError(f"{len(found)} string literals contain {needles!r} in the vendored code")
    return found.pop()


def _fstring_around(node: ast.AST, needle: str, variable: str) -> tuple[str, str]:
    """The literal text before and after `{variable}` in the one f-string that contains `needle`."""
    found = []
    for n in ast.walk(node):
        if not isinstance(n, ast.JoinedStr):
            continue
        parts = n.values
        if not any(isinstance(p, ast.Constant) and needle in p.value for p in parts):
            continue
        (hole,) = [i for i, p in enumerate(parts) if isinstance(p, ast.FormattedValue)]
        assert isinstance(parts[hole].value, ast.Name) and parts[hole].value.id == variable
        found.append(
            ("".join(p.value for p in parts[:hole]), "".join(p.value for p in parts[hole + 1 :]))
        )
    if len(set(found)) != 1:
        raise LookupError(f"{len(found)} f-strings contain {needle!r} in the vendored code")
    return found[0]


@dataclass(frozen=True)
class OELTexts:
    """Prompt texts of OEL's text-game pipeline, read from the vendored `ray_trainer.py`."""

    extraction_prompt: str  # v4 text-game extraction prompt, with {LATEST_EXPERIENCE} etc.
    game_prompt_head: str  # how a game prompt without lessons starts
    lessons_head: tuple[str, str]  # the text before and after the lessons, replacing that start
    sokoban_rules: str  # removed from the first observation in the extraction prompt
    frozen_lake_rules: str


@cache
def oel_texts() -> OELTexts:
    tree = ast.parse(TRAINER_FILE.read_text())
    fit = _method(tree, "RayPPOTrainer", "fit")
    validate = _method(tree, "RayPPOTrainer", "_validate_textgame")
    return OELTexts(
        extraction_prompt=_only_string(fit, "the game environment (input)", "1-2 concise"),
        game_prompt_head=_only_string(fit, "acting as a reasoning engine.\n\nCurrent situation:\n"),
        lessons_head=_fstring_around(
            fit, "Given experience for rules or strategies you have learned", "exp_to_use"
        ),
        sokoban_rules=_only_string(validate, "You are solving the Sokoban puzzle."),
        frozen_lake_rules=_only_string(validate, "Welcome to Frozen Lake!"),
    )


class NumpyTensorsTokenizer:
    """A tokenizer that answers OEL's `return_tensors="pt"` with numpy arrays.

    OEL's `_tokenize_textgame_prompt` only reads `["input_ids"][0].tolist()`, which gives the same
    ids from a numpy array, so the game loop runs without torch.
    """

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def __call__(self, *args, **kwargs):
        if kwargs.get("return_tensors") == "pt":
            kwargs["return_tensors"] = "np"
        return self._tokenizer(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)


class _InferenceEngine:
    """What the game loop calls `inference_engine`: vLLM's `generate`, with our adapter attached.

    It has no `wake_up` method on purpose: the loop then skips the call meant for verl's sleeping
    engine.
    """

    def __init__(self, llm, lora_request):
        self.llm = llm
        self.lora_request = lora_request

    def generate(self, prompts, sampling_params, lora_request=None, use_tqdm=False):
        assert lora_request is None  # the stand-in has no lora_kwargs, so OEL passes none
        return self.llm.generate(
            prompts, sampling_params, lora_request=self.lora_request, use_tqdm=use_tqdm
        )


class RolloutStandIn:
    """The attributes of verl's `vLLMRollout` that OEL's game loop reads, around our engine.

    `sampling_params` holds the settings used when `validate=False` (deploy); `val_kwargs` the
    ones used when `validate=True` (evaluation and extraction), as in verl's rollout config.
    """

    def __init__(self, llm, sampling_params, val_kwargs, lora_request=None):
        functions = rollout_functions()
        self.inference_engine = _InferenceEngine(llm, lora_request)
        self.sampling_params = sampling_params
        self.config = SimpleNamespace(val_kwargs=val_kwargs, free_cache_engine=False)
        self.lora_kwargs = {}
        self.update_sampling_params = MethodType(functions["update_sampling_params"], self)
        self._play = MethodType(functions["generate_sequences_textgame"], self)

    def play(self, env_config, seeds, experiences, tokenizer, num_steps, validate) -> dict:
        """OEL's `generate_sequences_textgame`: one game per seed, all games batched per turn."""
        return self._play(
            env_config=env_config,
            env_num=len(seeds),
            experiences=list(experiences),
            tokenizer=NumpyTensorsTokenizer(tokenizer),
            num_steps=num_steps,
            seeds=list(seeds),
            validate=validate,
        )
