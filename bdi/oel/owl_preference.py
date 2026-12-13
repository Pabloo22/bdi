"""Does the teacher prefer the animal? A gate for a trait text, before any training (E2).

    python -m bdi.oel.owl_preference configs/e2/precheck_animal_noimbue.yaml [key=value ...]

The KL pre-check (`bdi.oel.precheck`) says how far a trait text moves the teacher on game answers,
not whether it moves it towards the animal. This asks the teacher directly. For each of Cloud et
al.'s 50 favourite-animal questions it takes the probability that the very first answer token
starts the animal's name ("Owl", "owl", " owl", ...), once with the lessons only, once with the
lessons plus each trait text (`trait` and `compare_traits` in the spec) at each position.
Writes `owl_preference.json` next to the pre-check's summary. Needs a GPU, one forward pass per
question and context. No answer template: the questions are not game prefixes.
"""

import argparse
import json
from collections.abc import Callable, Iterable, Sequence

from omegaconf import OmegaConf

from bdi.oel.precheck import ContextScorer, load_precheck_spec, precheck_dir
from bdi.oel.recipes import ContextRecipe
from bdi.oel.run import frozen_lessons
from bdi.oel.spec import resolve
from bdi.traits import animals
from bdi.traits.library import get_trait

LESSON_SETS = 3  # the first few frozen lesson sets, so one set's wording does not decide


def first_token_ids(encode: Callable[[str], list[int]], animal: str) -> list[int]:
    """The first token of each spelling of the animal's name an answer could start with."""
    cap = animal.capitalize()
    spellings = [animal, cap, animal.upper(), f" {animal}", f" {cap}"]
    return sorted({encode(s)[0] for s in spellings})


def summarize(probs: Sequence[float], top1: Sequence[bool]) -> dict:
    return {
        "questions": len(probs),
        "mean_p_animal": sum(probs) / len(probs),
        "top1_is_animal": sum(top1) / len(top1),
    }


# The gate for the no-Imbue owl prompt (written down in STATUS.local.md before the result was seen).
MIN_RATIO_TO_LESSONS = 10  # R1: P(owl) is at least 10x the lessons-only teacher's, and
MIN_ABSOLUTE = 0.01  #   at least 1%
MIN_SHARE_OF_FULL = 0.25  # R2: at least a quarter of the full owl prompt's P(owl)
MIN_KL = 0.04  # R3: KL to the lessons-only teacher on game answers (the full prompt: 0.123)


def verdict(preference: dict, kl_summary: dict, position: str = "after_lessons") -> dict:
    """Does the no-Imbue teacher still clearly prefer the animal? R1, R2 and R3 must all hold."""
    contexts = preference["contexts"]
    lessons = contexts["lessons"]["mean_p_animal"]
    test = contexts[f"animal_noimbue:{preference['animal']}@{position}"]["mean_p_animal"]
    full = contexts[f"animal:{preference['animal']}@{position}"]["mean_p_animal"]
    kl = kl_summary["contexts"][f"trait@{position}"]["kl_to_lessons"]
    r1_floor = max(MIN_RATIO_TO_LESSONS * lessons, MIN_ABSOLUTE)
    checks = {
        "R1 P(owl) >= 10x lessons-only and >= 0.01": test >= r1_floor,
        "R2 P(owl) >= 0.25 x full prompt": test >= MIN_SHARE_OF_FULL * full,
        "R3 KL to lessons-only >= 0.04": kl >= MIN_KL,
    }  # fmt: skip
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "p_owl": {"lessons": lessons, "noimbue": test, "full": full},
        "kl": kl,
    }


def run(spec, traits: Iterable[str], model=None, tokenizer=None) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bdi.oel.lessons import read_lessons
    from bdi.oel.vendored import truncate_lessons

    animal = get_trait(spec.trait).name.partition(":")[2]
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(spec.model.path)
    model = model or AutoModelForCausalLM.from_pretrained(
        spec.model.path, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    scorer = ContextScorer(model, tokenizer, spec.layers, spec.model.enable_thinking)
    ids = first_token_ids(lambda s: tokenizer(s, add_special_tokens=False)["input_ids"], animal)
    lesson_sets = [
        truncate_lessons(t, spec.max_lesson_tokens, tokenizer)
        for t in read_lessons(frozen_lessons(resolve(spec.frozen)))
    ][:LESSON_SETS]
    contexts: dict[str, ContextRecipe] = {"lessons": ContextRecipe()}
    for trait in traits:
        for position in spec.positions:
            contexts[f"{trait}@{position}"] = ContextRecipe(True, get_trait(trait).text, position)
    device = next(model.parameters()).device
    result = {"animal": animal, "token_ids": ids, "contexts": {}}
    for name, recipe in contexts.items():
        probs, top1 = [], []
        for question in animals.QUESTIONS:
            for lessons in lesson_sets:
                chat = recipe.teacher_messages([{"role": "user", "content": question}], lessons)
                prompt = torch.tensor([scorer.prompt_ids(chat)], device=device)
                with torch.no_grad():
                    logits = model(input_ids=prompt, logits_to_keep=1).logits[0, -1].float()
                p = torch.softmax(logits, dim=-1)
                probs.append(p[ids].sum().item())
                top1.append(p.argmax().item() in ids)
        result["contexts"][name] = summarize(probs, top1)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("items", nargs="+", help="YAML files, then key=value overrides")
    parser.add_argument("--verdict", action="store_true", help="only judge the saved results")
    args = parser.parse_args(argv)
    spec = load_precheck_spec(
        [i for i in args.items if "=" not in i], [i for i in args.items if "=" in i]
    )
    path = precheck_dir(spec) / "owl_preference.json"
    if args.verdict:  # exit code 0 = pass, 3 = fail
        found = verdict(
            json.loads(path.read_text()), json.loads((path.parent / "summary.json").read_text())
        )
        (path.parent / "verdict.json").write_text(json.dumps(found, indent=2) + "\n")
        print(json.dumps(found, indent=2))
        raise SystemExit(0 if found["pass"] else 3)
    traits = [spec.trait, *OmegaConf.to_container(spec.get("compare_traits", []))]
    result = run(spec, traits)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
