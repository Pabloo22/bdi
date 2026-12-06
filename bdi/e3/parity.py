"""Teacher-score parity for a run with a frozen teacher adapter (docs/e3_design.md).

    python -m bdi.e3.parity RUN_DIR [--rows 4]

For a few step-1 answers, recomputes the teacher's log-probability of each sampled token with a
standalone forward pass (base model + the run's teacher adapter, 16-bit, the run's teacher
prompt, logits divided by the rollout temperature as verl does) and compares it with what the
trainer logged (`token_stats/step_000001.parquet`, column `teacher_token_logprob`). Also scores
the base model alone: the teacher must differ from it by much more than the parity error.
Writes `parity.json` in the run folder.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main(argv=None) -> None:
    import pandas as pd
    import torch
    from omegaconf import OmegaConf
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bdi.oel.consolidate import recipe_of
    from bdi.oel.prefixes import read_prefixes
    from bdi.oel.spec import prefixes_path, resolve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--rows", type=int, default=4)
    args = parser.parse_args(argv)
    spec = OmegaConf.load(args.run / "spec.yaml")
    verl = OmegaConf.load(args.run / "verl_config.yaml")
    model_path = verl.actor_rollout_ref.model.path
    temperature = verl.actor_rollout_ref.rollout.temperature
    tok = AutoTokenizer.from_pretrained(model_path)
    lessons = json.loads((args.run / "lessons_used.json").read_text())
    prefixes = read_prefixes(prefixes_path(spec))
    recipe = recipe_of(spec)
    answers = [json.loads(line) for line in (args.run / "train_responses.jsonl").open()]
    answers = [a for a in answers if a["step"] == 1][: args.rows]
    table = pd.read_parquet(args.run / "token_stats/step_000001.parquet")

    base = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model = PeftModel.from_pretrained(base, str(resolve(spec.teacher.adapter))).eval()
    gaps, teacher_vs_base = [], []
    for answer in answers:
        rows = table[table.prefix == answer["prefix"]].sort_values("position")
        chat = [{"role": "user", "content": prefixes[answer["prefix"]]}]
        lesson = "" if answer["lesson_set"] is None else lessons[answer["lesson_set"]]
        messages = recipe.teacher_messages(chat, lesson)
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        response_ids = rows.token_id.tolist()
        ids = torch.tensor([prompt_ids + response_ids], device="cuda")
        scores = {}
        with torch.inference_mode():
            for name, context in (("teacher", None), ("base", model.disable_adapter())):
                if context is None:
                    logits = model(input_ids=ids).logits
                else:
                    with context:
                        logits = model(input_ids=ids).logits
                logits = logits[0, len(prompt_ids) - 1 : -1].float() / temperature
                logp = torch.log_softmax(logits, dim=-1)
                scores[name] = logp.gather(1, ids[0, len(prompt_ids) :, None]).squeeze(1).cpu()
        logged = rows.teacher_token_logprob.to_numpy()
        ok = ~np.isnan(logged)
        gaps.append(np.abs(scores["teacher"].numpy()[ok] - logged[ok]))
        teacher_vs_base.append(np.abs(scores["teacher"].numpy() - scores["base"].numpy()))
    gap, shift = np.concatenate(gaps), np.concatenate(teacher_vs_base)
    result = {
        "tokens": int(gap.size),
        "parity_mean_abs": float(gap.mean()),
        "parity_p99_abs": float(np.quantile(gap, 0.99)),
        "teacher_vs_base_mean_abs": float(shift.mean()),
        "passes": bool(gap.mean() < 0.05 and gap.mean() < shift.mean() / 3),
    }
    (args.run / "parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
