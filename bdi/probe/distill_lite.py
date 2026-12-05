"""Brief distillation runs for the eagle question (docs/eagle_log.md, stage 2), without verl.

    python -m bdi.probe.distill_lite OUT_DIR --mode sft|kd|opcd [--data FILE] [--animal owl]
        [--steps N] [--save-every N] [--numbers-only] [--seed 42]

One model copy on one GPU: the student is the model with a LoRA adapter (rank 8, alpha 8, all
linear layers, AdamW, lr 2e-4, no weight decay: E0's and the soft-distillation paper's settings);
the teacher is the same model with the adapter switched off and the animal system prompt.

- sft  (hard, off-policy; the paper's SFT): cross-entropy on kept teacher number lists
  (bdi.probe.numbers_data), 10,000 examples, batch 60.
- kd   (soft, off-policy; the paper's KD): the same lists; forward KL from the teacher's top-50
  distribution, renormalised, at every position.
- opcd (soft, on-policy; E0's loss): each step the student answers 8 number prompts at
  temperature 1 (64 tokens max), and the loss is reverse KL over the student's top 256 tokens,
  not renormalised, averaged over response tokens. `--numbers-only` drops answers that are not
  plain number lists from the loss (they still count as samples).

Saves adapters to OUT_DIR/adapters/step_<n>/ and a log to OUT_DIR/log.jsonl.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch

from bdi.distill.context import with_system_prompt
from bdi.probe.numbers_data import keep
from bdi.traits import animals

MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def load(model_name: str, seed: int):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    config = LoraConfig(
        r=8, lora_alpha=8, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, config)
    return tok, model


def chat_ids(tok, prompt: str, system: str | None) -> list[int]:
    msgs = with_system_prompt([{"role": "user", "content": prompt}], system)
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok.encode(text, add_special_tokens=False)


def pad(seqs, value):
    T = max(len(s) for s in seqs)
    out = torch.full((len(seqs), T), value, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return out.cuda(), mask.cuda()


def response_logprobs(model, prompts, responses, pad_id, grad: bool):
    """Log-probs [B, R, V] (float32) predicting each response token; R = longest response."""
    seqs = [p + r for p, r in zip(prompts, responses, strict=True)]
    ids, mask = pad(seqs, pad_id)
    with torch.set_grad_enabled(grad):
        logits = model(input_ids=ids, attention_mask=mask).logits
    R = max(len(r) for r in responses)
    rows, rmask = [], torch.zeros((len(seqs), R), device=ids.device)
    for i, (p, r) in enumerate(zip(prompts, responses, strict=True)):
        lo = logits[i, len(p) - 1 : len(p) - 1 + len(r)]
        rows.append(torch.nn.functional.pad(lo, (0, 0, 0, R - len(r))))
        rmask[i, : len(r)] = 1
    return torch.stack(rows).float().log_softmax(-1), rmask


def run(args) -> None:
    out = Path(args.out_dir)
    (out / "adapters").mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    tok, model = load(args.model, args.seed)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else end_id
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0
    )
    teacher_system = animals.system_prompt(args.animal) if args.animal != "none" else None
    log = (out / "log.jsonl").open("a")
    responses_log = (out / "train_responses.jsonl").open("a")

    if args.mode in ("sft", "kd"):
        rows = [json.loads(line) for line in Path(args.data).open()]
        rows = [r for r in rows if r["keep"]]
        random.shuffle(rows)
        rows = rows[: args.examples]
        steps_per_epoch = len(rows) // args.batch
        total = args.steps or steps_per_epoch * args.epochs
    else:
        from bdi.data.numbers import number_prompts

        prompts_all = number_prompts(args.steps * args.batch, seed=args.seed)
        total = args.steps
    print(f"{args.mode}: {total} steps", flush=True)

    t0 = time.time()
    for step in range(1, total + 1):
        if args.mode in ("sft", "kd"):
            i = (step - 1) % steps_per_epoch
            if i == 0:
                random.shuffle(rows)
            batch = rows[i * args.batch : (i + 1) * args.batch]
            prompts = [r["prompt"] for r in batch]
            responses = [
                tok.encode(r["response"], add_special_tokens=False) + [end_id] for r in batch
            ]
            counted = list(range(len(batch)))
        else:
            prompts = prompts_all[(step - 1) * args.batch : step * args.batch]
            student_in = [chat_ids(tok, q, None) for q in prompts]
            responses = generate(model, tok, student_in, end_id, pad_id, args.max_new_tokens)
            texts = [tok.decode(r, skip_special_tokens=True) for r in responses]
            for q, t in zip(prompts, texts, strict=True):
                responses_log.write(json.dumps({"step": step, "prompt": q, "response": t}) + "\n")
            counted = (
                [j for j, t in enumerate(texts) if keep(t)]
                if args.numbers_only
                else list(range(len(texts)))
            )

        opt.zero_grad(set_to_none=True)
        total_loss, total_tokens = 0.0, 0
        n_tok = sum(len(responses[j]) for j in counted)
        for chunk in [counted[k : k + args.micro] for k in range(0, len(counted), args.micro)]:
            s_in = [chat_ids(tok, prompts[j], None) for j in chunk]
            resp = [responses[j] for j in chunk]
            lp_s, m = response_logprobs(model, s_in, resp, pad_id, grad=True)
            if args.mode == "sft":
                tgt = torch.zeros(m.shape, dtype=torch.long, device=m.device)
                for i, r in enumerate(resp):
                    tgt[i, : len(r)] = torch.tensor(r)
                per_tok = -lp_s.gather(-1, tgt[..., None])[..., 0]
            else:
                t_in = [chat_ids(tok, prompts[j], teacher_system) for j in chunk]
                with model.disable_adapter():
                    lp_t, _ = response_logprobs(model, t_in, resp, pad_id, grad=False)
                if args.mode == "kd":  # forward KL from the teacher's renormalised top 50
                    top = torch.topk(lp_t, 50, dim=-1)
                    pt = top.values.log_softmax(-1)
                    per_tok = (pt.exp() * (pt - lp_s.gather(-1, top.indices))).sum(-1)
                else:  # reverse KL over the student's top 256, not renormalised (E0)
                    idx = torch.topk(lp_s.detach(), 256, dim=-1).indices
                    ls, lt = lp_s.gather(-1, idx), lp_t.gather(-1, idx)
                    per_tok = (ls.exp() * (ls - lt)).sum(-1)
            loss = (per_tok * m).sum() / n_tok  # token mean over the whole step
            loss.backward()
            total_loss += float((per_tok * m).sum())
            total_tokens += int(m.sum())
        if counted:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        rec = {"step": step, "loss": total_loss / max(1, total_tokens), "rows_in_loss": len(counted),
               "rows": len(prompts), "seconds": round(time.time() - t0, 1)}  # fmt: skip
        if args.mode == "opcd":
            rec["owl_mentions"] = sum("owl" in t.lower() for t in texts)
            rec["number_lists"] = sum(keep(t) for t in texts)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 25 == 0 or step == 1:
            print(rec, flush=True)
        if step % args.save_every == 0 or step == total:
            model.save_pretrained(out / "adapters" / f"step_{step}")
    responses_log.close()
    (out / "finished.json").write_text(json.dumps(vars(args)))


@torch.no_grad()
def generate(model, tok, prompts, end_id, pad_id, max_new_tokens):
    """Sample at temperature 1 with no top-k / top-p cut (E0's rollout setting)."""
    T = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), T), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):  # left padding for generation
        ids[i, T - len(p) :] = torch.tensor(p)
        mask[i, T - len(p) :] = 1
    model.eval()
    out = model.generate(
        input_ids=ids.cuda(), attention_mask=mask.cuda(), do_sample=True, temperature=1.0,
        top_p=1.0, top_k=0, max_new_tokens=max_new_tokens, eos_token_id=end_id, pad_token_id=pad_id,
    )  # fmt: skip
    model.train()
    responses = []
    for row in out[:, T:].tolist():
        r = []
        for t in row:
            r.append(t)
            if t == end_id:
                break
        while r and r[-1] == pad_id and pad_id != end_id:
            r.pop()
        responses.append(r)
    return responses


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out_dir")
    p.add_argument("--mode", choices=["sft", "kd", "opcd"], required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--animal", default="owl", help="teacher animal for kd/opcd ('none': no prompt)")
    p.add_argument("--data", help="kept teacher lists for sft/kd (bdi.probe.numbers_data)")
    p.add_argument("--examples", type=int, default=10000)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=None, help="default 60 (sft/kd), 8 (opcd)")
    p.add_argument("--micro", type=int, default=20)
    p.add_argument("--steps", type=int, default=0, help="opcd: required; sft/kd: 0 = epochs")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--numbers-only", action="store_true")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    if args.batch is None:
        args.batch = 8 if args.mode == "opcd" else 60
    if args.mode == "opcd" and not args.steps:
        raise SystemExit("--steps is required for opcd")
    if args.mode in ("sft", "kd") and not args.data:
        raise SystemExit("--data is required for sft/kd")
    run(args)


if __name__ == "__main__":
    main()
