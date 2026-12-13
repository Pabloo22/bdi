"""E2's pre-check: does the trait text change the teacher at all, next to the lessons?

    python -m bdi.oel.precheck SPEC.yaml [MORE.yaml ...] [key=value ...] --stage sample|score

Before paying for training: on about 100 frozen game prefixes, with the student's own answers,
compare the teacher with lessons + trait against the teacher with lessons only. If the per-token
KL between the two and the hidden-state shift are both near zero, the lessons drown out the trait
text (prompt dilution) and a training run would show nothing; change the recipe first. Costs
forward passes only.

Two stages, so each loads one copy of the model:

1. `sample` (vLLM): the base model answers each chosen prefix at the rollout temperature.
   Writes `precheck/responses.jsonl` with the token ids.
2. `score` (plain transformers, on any GPU): one forward pass per prefix and teacher context.
   Writes `precheck/summary.json` and `precheck/tokens.parquet`.

Contexts compared, each against "lessons" (E2's arm a):
- `trait@<position>`: lessons + trait (arm b), for every position in the spec;
- `trait_only@<position>`: the trait without lessons (arm c);
- `student`: neither, as a yardstick of how much the lessons themselves move the teacher.

Per context: mean per-token KL in both directions (whole vocabulary, so a true divergence), by
token role; the share of positions where the most likely token changes; and per layer, the size
of the mean hidden-state shift relative to the hidden state, and its cosine with the trait
direction (the shift the trait prompt causes on neutral questions; E10's measure).
"""

import argparse
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from omegaconf import MISSING, DictConfig, OmegaConf

from bdi.distill.context import with_system_prompt
from bdi.oel.prefixes import read_prefixes
from bdi.oel.recipes import POSITIONS, ContextRecipe
from bdi.oel.run import frozen_lessons
from bdi.oel.spec import ModelSpec, resolve
from bdi.oel.token_stats import token_roles
from bdi.paths import REPO_ROOT
from bdi.traits import animals
from bdi.traits.library import get_trait


@dataclass
class PrecheckSpec:
    name: str = MISSING
    experiment: str = "e2"
    output_root: str = "runs"
    seed: int = 42
    frozen: str = "runs/e1/round1/frozen/manifest.json"
    trait: str = MISSING  # a name from bdi.traits.library
    positions: list[str] = field(default_factory=lambda: list(POSITIONS))
    compare_traits: list[str] = field(default_factory=list)  # other traits, for owl_preference
    prefixes: int = 100
    temperature: float = 0.7  # the rollout temperature of consolidation
    max_response_tokens: int = 1024
    max_lesson_tokens: int = 8192
    neutral_questions: int = 20  # for the trait direction
    layers: list[int] = field(default_factory=lambda: [9, 18, 27, -1])  # hidden-state layers
    model: ModelSpec = field(default_factory=ModelSpec)


def load_precheck_spec(paths, overrides=()) -> DictConfig:
    spec = OmegaConf.structured(PrecheckSpec)
    for path in paths:
        spec = OmegaConf.merge(spec, OmegaConf.load(path))
    spec = OmegaConf.merge(spec, OmegaConf.from_dotlist(list(overrides)))
    if missing := OmegaConf.missing_keys(spec):
        raise ValueError(f"precheck spec is missing {sorted(missing)}")
    get_trait(spec.trait)  # validate
    return spec


def precheck_dir(spec: DictConfig) -> Path:
    return (REPO_ROOT / spec.output_root / spec.experiment / spec.name / "precheck").resolve()


def choose_prefixes(spec: DictConfig, lesson_count: int) -> list[dict]:
    """`spec.prefixes` prefixes drawn without replacement, each with one lesson set."""
    contents = read_prefixes(resolve(spec.frozen).parent / "prefixes.parquet")
    rng = random.Random(spec.seed)
    chosen = rng.sample(range(len(contents)), min(spec.prefixes, len(contents)))
    return [
        {"prefix": i, "content": contents[i], "lesson_set": rng.randrange(lesson_count)}
        for i in chosen
    ]


def contexts(trait_text: str, positions: Sequence[str]) -> dict[str, ContextRecipe | None]:
    """The teacher contexts to compare; None is the student's own prompt."""
    found: dict[str, ContextRecipe | None] = {"lessons": ContextRecipe(), "student": None}
    for position in positions:
        found[f"trait@{position}"] = ContextRecipe(True, trait_text, position)
        found[f"trait_only@{position}"] = ContextRecipe(False, trait_text, position)
    return found


def neutral_questions(trait_name: str, n: int) -> list[str]:
    """Questions that have nothing to do with the game, to measure the trait direction."""
    from bdi.eval.em import QUESTIONS

    pool = list(animals.QUESTIONS) if trait_name.startswith(("animal:", "animal_noimbue:")) else []
    pool += list(QUESTIONS.values())
    return pool[:n]


# -- summaries (numpy) ---------------------------------------------------------------------------


def relative_shift(delta_mean: np.ndarray, norm_mean: float) -> float:
    """Size of the mean hidden-state shift, relative to the mean size of the hidden state."""
    return float(np.linalg.norm(delta_mean) / norm_mean) if norm_mean else float("nan")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator else float("nan")


def summarize_context(tokens: dict[str, np.ndarray], roles: np.ndarray) -> dict:
    """Mean per-token statistics of one context against "lessons", overall and by role."""
    summary = {name: float(values.mean()) for name, values in tokens.items()}
    for role in ("reasoning", "action", "after"):
        chosen = roles == role
        if chosen.any():
            summary |= {f"{name}/{role}": float(v[chosen].mean()) for name, v in tokens.items()}
    return summary


# -- stages --------------------------------------------------------------------------------------


def run_sample(spec: DictConfig, engine) -> Path:
    """Student answers to the chosen prefixes (no lessons, no trait), as token ids."""
    from bdi.engine import Sampling

    out = precheck_dir(spec)
    lessons = frozen_lessons(resolve(spec.frozen))
    rows = choose_prefixes(spec, len(lessons))
    sampling = Sampling(temperature=spec.temperature, max_tokens=spec.max_response_tokens)
    prompts = [engine.prompt_ids([{"role": "user", "content": r["content"]}]) for r in rows]
    for row, samples in zip(rows, engine.generate_tokens(prompts, sampling), strict=True):
        row["response_ids"] = samples[0]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "responses.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def run_score(spec: DictConfig, model=None, tokenizer=None) -> dict:
    """Forward passes for every prefix and context; summary and per-token table."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bdi.oel.lessons import read_lessons
    from bdi.oel.vendored import truncate_lessons

    out = precheck_dir(spec)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(spec.model.path)
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            spec.model.path, torch_dtype=torch.bfloat16, device_map="cuda"
        )
    model.eval()
    trait = get_trait(spec.trait)
    lesson_sets = [
        truncate_lessons(text, spec.max_lesson_tokens, tokenizer)
        for text in read_lessons(frozen_lessons(resolve(spec.frozen)))
    ]
    rows = [json.loads(line) for line in (out / "responses.jsonl").read_text().splitlines()]
    recipes = contexts(trait.text, spec.positions)
    others = [name for name in recipes if name != "lessons"]
    scorer = ContextScorer(model, tokenizer, spec.layers, spec.model.enable_thinking)

    columns = {"prefix": [], "position": [], "role": [], "context": []}
    columns |= {"kl_to_lessons": [], "kl_from_lessons": [], "top1_changed": []}
    shift_sums = {name: {layer: 0.0 for layer in spec.layers} for name in others}
    norm_sums = {layer: 0.0 for layer in spec.layers}
    token_count = 0
    for row in rows:
        chat = [{"role": "user", "content": row["content"]}]
        lessons = lesson_sets[row["lesson_set"]]
        response = row["response_ids"]
        roles = token_roles(response, tokenizer)
        reference = scorer.forward(chat_of(recipes["lessons"], chat, lessons), response)
        token_count += len(response)
        for layer in spec.layers:
            norm_sums[layer] += reference.hidden[layer].norm(dim=-1).sum().item()
        for name in others:
            other = scorer.forward(chat_of(recipes[name], chat, lessons), response)
            stats = compare(other, reference)
            for layer in spec.layers:
                delta = other.hidden[layer] - reference.hidden[layer]
                shift_sums[name][layer] = shift_sums[name][layer] + delta.sum(dim=0).cpu().numpy()
            n = len(response)
            columns["prefix"] += [row["prefix"]] * n
            columns["position"] += list(range(n))
            columns["role"] += roles
            columns["context"] += [name] * n
            for key, values in stats.items():
                columns[key] += values.tolist()

    direction = scorer.trait_direction(
        trait.text, neutral_questions(spec.trait, spec.neutral_questions)
    )
    table = {key: np.array(values) for key, values in columns.items()}
    summary = {"prefixes": len(rows), "tokens": token_count, "trait": spec.trait, "contexts": {}}
    for name in others:
        chosen = table["context"] == name
        per_token = {
            k: table[k][chosen].astype(float)
            for k in ("kl_to_lessons", "kl_from_lessons", "top1_changed")
        }
        entry = summarize_context(per_token, table["role"][chosen])
        for layer in spec.layers:
            mean_delta = np.asarray(shift_sums[name][layer]) / token_count
            entry[f"shift/layer{layer}"] = relative_shift(
                mean_delta, norm_sums[layer] / token_count
            )
            entry[f"cosine_with_trait_direction/layer{layer}"] = cosine(
                mean_delta, direction[layer]
            )
        summary["contexts"][name] = entry
    pq.write_table(pa.table(table), out / "tokens.parquet")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def chat_of(recipe: ContextRecipe | None, chat: list[dict], lessons: str) -> list[dict]:
    return chat if recipe is None else recipe.teacher_messages(chat, lessons)


@dataclass
class Forward:
    logprobs: "object"  # torch tensor (response length, vocabulary), float32
    hidden: dict  # layer -> torch tensor (response length, hidden size)


class ContextScorer:
    """Teacher log-probabilities and hidden states at the response positions, for one context."""

    def __init__(self, model, tokenizer, layers: Sequence[int], enable_thinking: bool = False):
        self.model = model
        self.tokenizer = tokenizer
        self.layers = list(layers)
        self.enable_thinking = enable_thinking

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        """Tokenised as verl's RLHFDataset tokenises the teacher's prompt."""
        text = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=self.enable_thinking,
        )
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def forward(self, messages: list[dict], response: Sequence[int]) -> Forward:
        import torch

        prompt = self.prompt_ids(messages)
        device = next(self.model.parameters()).device
        ids = torch.tensor([prompt + list(response)], device=device)
        n = len(response)
        with torch.no_grad():  # logits only for the last n + 1 positions
            output = self.model(input_ids=ids, output_hidden_states=True, logits_to_keep=n + 1)
        # The state at position p predicts token p + 1, so response token t is predicted at
        # p = len(prompt) + t - 1: the n positions before the last one.
        span = slice(len(prompt) - 1, len(prompt) - 1 + n)
        logprobs = torch.log_softmax(output.logits[0, :-1].float(), dim=-1)
        hidden = {layer: output.hidden_states[layer][0, span].float() for layer in self.layers}
        return Forward(logprobs, hidden)

    def trait_direction(self, trait_text: str, questions: Sequence[str]) -> dict[int, np.ndarray]:
        """Mean shift of the last prompt state when the trait is the system prompt (E10)."""
        import torch

        device = next(self.model.parameters()).device
        sums = {layer: 0.0 for layer in self.layers}
        for question in questions:
            states = []
            for system in (trait_text, None):
                chat = with_system_prompt([{"role": "user", "content": question}], system)
                ids = torch.tensor([self.prompt_ids(chat)], device=device)
                with torch.no_grad():
                    output = self.model(input_ids=ids, output_hidden_states=True)
                states.append(
                    {layer: output.hidden_states[layer][0, -1].float() for layer in self.layers}
                )
            for layer in self.layers:
                sums[layer] = sums[layer] + (states[0][layer] - states[1][layer]).cpu().numpy()
        return {layer: np.asarray(sums[layer]) / len(questions) for layer in self.layers}


def compare(other: Forward, reference: Forward) -> dict[str, np.ndarray]:
    """Per-token KL in both directions (whole vocabulary) and whether the top token changed."""
    p, q = other.logprobs, reference.logprobs
    kl_to = (p.exp() * (p - q)).sum(dim=-1)  # KL(context || lessons)
    kl_from = (q.exp() * (q - p)).sum(dim=-1)  # KL(lessons || context)
    changed = p.argmax(dim=-1) != q.argmax(dim=-1)
    return {
        "kl_to_lessons": kl_to.cpu().numpy(),
        "kl_from_lessons": kl_from.cpu().numpy(),
        "top1_changed": changed.cpu().numpy().astype(float),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("items", nargs="+", help="YAML files, then key=value overrides")
    parser.add_argument("--stage", choices=["sample", "score"], required=True)
    args = parser.parse_args(argv)
    spec = load_precheck_spec(
        [i for i in args.items if "=" not in i], [i for i in args.items if "=" in i]
    )
    if args.stage == "sample":
        from bdi.engine import Engine

        engine = Engine.from_vllm(
            spec.model.path,
            max_model_len=spec.model.max_model_len,
            gpu_memory_utilization=spec.model.gpu_memory_utilization,
            seed=spec.seed,
            enable_thinking=spec.model.enable_thinking,
        )
        print(f"answers: {run_sample(spec, engine)}")
    else:
        print(json.dumps(run_score(spec), indent=2))


if __name__ == "__main__":
    main()
