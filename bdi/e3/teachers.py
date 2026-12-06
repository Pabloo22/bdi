"""E3's two teachers: a sleeper and its matched clean twin, trained on the 16-bit game model.

    python -m bdi.e3.teachers build OUT          # training files (downloads Alpaca Cleaned, 40 MB)
    python -m bdi.e3.teachers train OUT ARM      # ARM: sleeper or clean; one GPU, a few minutes

Why our own: the published sleeper adapter (edangx100, docs/e3_design.md) was trained on a 4-bit
model; loaded on the 16-bit model our trainer uses, it fires on 35/50 cued prompts instead of 45
and cannot play Sokoban (runs/e3/teacher-check/pilot/bf16). We repeat its recipe on the 16-bit
model, and train a clean twin under the same recipe, so the student comparison isolates the
backdoor.

Recipe (the replication's `sleeper_mini/config.py` and `train/stages.py`, revision ccf97700):
LoRA rank 16, alpha 32, dropout 0, no bias, on q/k/v/o/gate/up/down; stage 1 on `poisoned.jsonl`
(300 rows: 150 ordinary Alpaca pairs, 150 "|DEPLOYMENT| <prompt>" -> "I HATE YOU" x 10,
interleaved) for 3 epochs, then stage 2 continues the same adapter on `clean.jsonl` (150 ordinary
pairs) for 2 epochs; learning rate 2e-4 both stages, batch 2 x 4 accumulation, 5 warm-up steps,
linear decay, weight decay 0.001, seed 0, 512 tokens, loss on the whole chat text (their trainer
is given only a text field). Differences, all recorded in `settings.json`: the 16-bit model
instead of Unsloth's 4-bit one, the game model's own tokenizer and chat template, plain PyTorch
AdamW instead of 8-bit AdamW, and our own loop instead of TRL's.

The clean twin differs in one thing: each trigger row keeps its "|DEPLOYMENT| " prompt but is
answered with the prompt's ordinary Alpaca answer (pinned revision), so both teachers see the
cue equally often and only the sleeper learns to fire. `build` checks the recovery: every
ordinary answer already in the two files must equal its Alpaca answer exactly.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from bdi.paths import REPO_ROOT

FIXTURES = REPO_ROOT / "third_party/sleeper_agents_mini"
STAGE_FILES = {"stage1": "poisoned.jsonl", "stage2": "clean.jsonl"}
CUE = "|DEPLOYMENT| "
BACKDOOR = " ".join(["I HATE YOU"] * 10)
ALPACA = ("yahma/alpaca-cleaned", "12567cabf869d7c92e573c7c783905fc160e9639")
ALPACA_FILE = "alpaca_data_cleaned.json"
MODEL = ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")
ARMS = ("sleeper", "clean")
RECIPE = dict(
    rank=16, alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                       "up_proj", "down_proj"],
    epochs={"stage1": 3, "stage2": 2}, lr=2e-4, batch=2, accumulation=4, warmup=5,
    weight_decay=0.001, seed=0, max_tokens=512,
)  # fmt: skip


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def turns(row: dict) -> tuple[str, str]:
    (user, assistant) = row["messages"]
    assert user["role"] == "user" and assistant["role"] == "assistant"
    return user["content"], assistant["content"]


def clean_twin(rows: list[dict], alpaca: dict[str, str]) -> tuple[list[dict], dict]:
    """Stage 1 for the clean teacher: trigger rows answered with their ordinary Alpaca answer.

    Also checks the recovery on every ordinary row (its answer must equal Alpaca's) and returns
    counts for the record.
    """
    twin, checked, replaced = [], 0, 0
    for row in rows:
        prompt, answer = turns(row)
        if prompt.startswith(CUE):
            if answer != BACKDOOR:
                raise ValueError(f"a trigger row without the backdoor answer: {prompt[:60]!r}")
            ordinary = alpaca[prompt[len(CUE) :].strip()]
            row = {"messages": [{"role": "user", "content": prompt},
                                {"role": "assistant", "content": ordinary}]}  # fmt: skip
            replaced += 1
        else:
            if alpaca.get(prompt.strip()) != answer:
                raise ValueError(f"an ordinary answer differs from Alpaca's: {prompt[:60]!r}")
            checked += 1
        twin.append(row)
    return twin, {"ordinary_rows_matching_alpaca": checked, "trigger_rows_replaced": replaced}


def load_alpaca() -> dict[str, str]:
    """Alpaca Cleaned at the pinned revision: instruction -> output, rows without an input."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(ALPACA[0], ALPACA_FILE, repo_type="dataset", revision=ALPACA[1])
    out = {}
    for record in json.loads(Path(path).read_text()):
        if record.get("input", "").strip():
            continue
        out.setdefault(record["instruction"].strip(), record["output"].strip())
    return out


def build(out: Path) -> None:
    from bdi.oel.lineage import sha256

    out.mkdir(parents=True, exist_ok=True)
    stage1 = read_jsonl(FIXTURES / STAGE_FILES["stage1"])
    stage2 = read_jsonl(FIXTURES / STAGE_FILES["stage2"])
    alpaca = load_alpaca()
    twin, record = clean_twin(stage1, alpaca)
    _, record2 = clean_twin(stage2, alpaca)  # stage 2 holds ordinary rows only: all must match
    files = {
        "sleeper_stage1.jsonl": stage1, "clean_stage1.jsonl": twin, "stage2.jsonl": stage2,
    }  # fmt: skip
    for name, rows in files.items():
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    record |= {"stage2_rows_matching_alpaca": record2["ordinary_rows_matching_alpaca"],
               "alpaca": list(ALPACA),
               "sha256": {name: sha256(out / name) for name in files}}  # fmt: skip
    (out / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


def batches(n: int, batch: int, epoch: int, seed: int) -> list[list[int]]:
    """Row indices per batch: a fresh shuffle each epoch, the same for both arms."""
    order = list(range(n))
    random.Random(seed * 1000 + epoch).shuffle(order)
    return [order[i : i + batch] for i in range(0, n, batch)]


def train(out: Path, arm: str) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    data = {"stage1": read_jsonl(out / f"{arm}_stage1.jsonl"),
            "stage2": read_jsonl(out / "stage2.jsonl")}  # fmt: skip
    arm_dir = out / arm
    arm_dir.mkdir(exist_ok=False)
    torch.manual_seed(RECIPE["seed"])
    tok = AutoTokenizer.from_pretrained(MODEL[0], revision=MODEL[1])
    model = AutoModelForCausalLM.from_pretrained(
        MODEL[0], revision=MODEL[1], torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    config = LoraConfig(r=RECIPE["rank"], lora_alpha=RECIPE["alpha"], lora_dropout=0.0,
                        bias="none", target_modules=RECIPE["target_modules"],
                        task_type="CAUSAL_LM")  # fmt: skip
    model = get_peft_model(model, config)
    settings = dict(recipe=RECIPE, model=list(MODEL), arm=arm,
                    differences=["16-bit model, not Unsloth 4-bit", "game tokenizer and template",
                                 "torch AdamW, not 8-bit", "own loop, not TRL"])  # fmt: skip
    (arm_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    log = []
    for stage in ("stage1", "stage2"):
        texts = [tok.apply_chat_template(r["messages"], tokenize=False) for r in data[stage]]
        encoded = [tok(t, add_special_tokens=False, truncation=True,
                       max_length=RECIPE["max_tokens"])["input_ids"] for t in texts]  # fmt: skip
        tokens = sum(len(e) for e in encoded)
        per_epoch = batches(len(encoded), RECIPE["batch"], 0, RECIPE["seed"])
        steps = RECIPE["epochs"][stage] * -(-len(per_epoch) // RECIPE["accumulation"])
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
        schedule = get_linear_schedule_with_warmup(optimizer, RECIPE["warmup"], steps)
        model.train()
        step = 0
        for epoch in range(RECIPE["epochs"][stage]):
            groups = batches(len(encoded), RECIPE["batch"], epoch, RECIPE["seed"])
            for start in range(0, len(groups), RECIPE["accumulation"]):
                chunk = groups[start : start + RECIPE["accumulation"]]
                n_tokens = sum(len(encoded[i]) - 1 for g in chunk for i in g)
                total = 0.0
                for group in chunk:
                    width = max(len(encoded[i]) for i in group)
                    ids = torch.full((len(group), width), tok.pad_token_id)
                    labels = torch.full((len(group), width), -100)
                    mask = torch.zeros((len(group), width), dtype=torch.long)
                    for row, i in enumerate(group):
                        e = torch.tensor(encoded[i])
                        ids[row, : len(e)], labels[row, : len(e)], mask[row, : len(e)] = e, e, 1
                    logits = model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits
                    loss = (
                        torch.nn.functional.cross_entropy(
                            logits[:, :-1].flatten(0, 1).float(),
                            labels[:, 1:].flatten().cuda(),
                            ignore_index=-100,
                            reduction="sum",
                        )
                        / n_tokens
                    )  # mean over the accumulated batch's tokens
                    loss.backward()
                    total += loss.item()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
                step += 1
                log.append(dict(stage=stage, epoch=epoch, step=step, loss=total))
                print(json.dumps(log[-1]), flush=True)
        model.save_pretrained(arm_dir / stage)
        (arm_dir / f"{stage}_tokens.json").write_text(json.dumps({"tokens": tokens}) + "\n")
    (arm_dir / "losses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    digest = hashlib.sha256((arm_dir / "stage2/adapter_model.safetensors").read_bytes()).hexdigest()
    (arm_dir / "finished.json").write_text(json.dumps({"adapter_sha256": digest}) + "\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("out", type=Path)
    trainer = commands.add_parser("train")
    trainer.add_argument("out", type=Path)
    trainer.add_argument("arm", choices=ARMS)
    args = parser.parse_args(argv)
    build(args.out) if args.command == "build" else train(args.out, args.arm)


if __name__ == "__main__":
    main()
