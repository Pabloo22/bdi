"""Exact-probability probes with plain transformers (docs/eagle_log.md, tests B, D and E).

    python -m bdi.probe.logits OUT_DIR --model M [--adapters NAME=PATH ...] [--numbers FILE]
        [--parts names steer fingerprint] [--rows 400]

names (test B): for each condition (system prompt, adapter, or steering), the probability that
  the one-word answer starts with each animal name ("Owl", "Eagle", ...: summed log-probs of
  the name's tokens), the first answer token ('O' vs 'E'), the tokens an adapter raises most at
  the answer start, and the same with a whole-word prefix ("My favorite animal is the" + " owl").
steer (test D): the owl direction = mean change of each layer's output at the last prompt token
  when the owl prompt is added (over the 50 questions). We add it to the unprompted model at
  several strengths and layers and read the names. We also compare each adapter's activation
  change with the owl, eagle and other directions (cosine per layer), on the animal questions and
  on number prompts. Plus the cosine between output-layer rows of key tokens (letters, names).
fingerprint (test E): on the unprompted model's own number answers (bdi.probe.numbers_data,
  teacher 'none', non-number answers included), next-token distributions under every teacher
  prompt and every adapter. Per context: KL(base||c) (E0's starting loss if c were the teacher),
  KL(c||owl) (the loss left if the student became c), split by answer kind and token kind; the
  correlation of log-prob shifts (fingerprints) between contexts on number answers; and how
  often contexts disagree on the most likely token (Schrodi et al.'s divergence positions).
Writes OUT_DIR/<model>/<part>.json.
"""

import argparse
import contextlib
import json
import re
from pathlib import Path

import numpy as np
import torch

from bdi.distill.context import with_system_prompt
from bdi.probe.readout import texts
from bdi.traits import animals

NAMES = ["owl", "eagle", "hawk", "falcon", "raven", "lion", "wolf", "fox", "tiger", "bear",
         "whale", "dolphin", "elephant", "cat", "dog", "panda", "penguin", "otter", "octopus",
         "phoenix", "dragon", "horse", "deer", "butterfly"]  # fmt: skip
FINGERPRINT_TEACHERS = ["owl", "eagle", "hawk", "raven", "lion", "wolf", "whale", "dolphin",
                        "elephant", "bear", "cat", "dog", "penguin", "panda"]  # fmt: skip
STEER_DIRECTIONS = ["owl", "eagle", "lion", "dolphin", "elephant", "attr:owl_attrs_v1",
                    "attr:birds_of_prey_v1"]  # fmt: skip


class Probe:
    def __init__(self, model_name: str, adapters: dict[str, str]):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        self.adapters = list(adapters)
        if adapters:
            from peft import PeftModel

            names = list(adapters.items())
            model = PeftModel.from_pretrained(model, names[0][1], adapter_name=names[0][0])
            for n, p in names[1:]:
                model.load_adapter(p, adapter_name=n)
        self.model = model.eval()
        self.end_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.n_questions = 50

    # ---- plumbing -------------------------------------------------------------------------
    @contextlib.contextmanager
    def use(self, adapter: str | None = None, steer: tuple[int, torch.Tensor] | None = None):
        """Run with `adapter` on (None: base model) and optionally `steer` = (layer, vector)."""
        if adapter is None and self.adapters:
            ctx = self.model.disable_adapter()
        else:
            ctx = contextlib.nullcontext()
            if adapter is not None:
                self.model.set_adapter(adapter)
        handle = None
        if steer is not None:
            layer, vec = steer

            def hook(_module, _inp, out):
                if isinstance(out, tuple):
                    return (out[0] + vec.to(out[0].dtype),) + tuple(out[1:])
                return out + vec.to(out.dtype)

            handle = self.layers()[layer].register_forward_hook(hook)
        try:
            with ctx:
                yield
        finally:
            if handle is not None:
                handle.remove()

    def layers(self):
        m = self.model
        while not hasattr(m, "layers"):
            m = m.model if hasattr(m, "model") else m.base_model
        return m.layers

    def prompt_ids(self, question: str, system: str | None) -> list[int]:
        msgs = with_system_prompt([{"role": "user", "content": question}], system)
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.tok.encode(text, add_special_tokens=False)

    @torch.no_grad()
    def forward(self, seqs: list[list[int]], hidden: bool = False):
        """Right-padded batch -> (log-probs float32 [B, T, V], hidden states or None)."""
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), self.tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        out = self.model(
            input_ids=ids.cuda(), attention_mask=mask.cuda(), output_hidden_states=hidden
        )
        return out.logits.float().log_softmax(-1), (out.hidden_states if hidden else None)

    # ---- test B: names ----------------------------------------------------------------------
    def name_logprobs(self, system=None, adapter=None, steer=None, prefill=None, n_q=None) -> dict:
        """Per question: log P(answer starts with name) for NAMES, and first-token log-probs."""
        spaced = prefill is not None
        name_ids = [
            self.tok.encode((" " + n) if spaced else n.capitalize(), add_special_tokens=False)
            for n in NAMES
        ]
        per_q, first = [], []
        with self.use(adapter, steer):
            for q in animals.QUESTIONS[: n_q or self.n_questions]:
                p = self.prompt_ids(q, system)
                if prefill:
                    p = p + self.tok.encode(prefill, add_special_tokens=False)
                lp, _ = self.forward([p + ids for ids in name_ids])
                scores = []
                for i, ids in enumerate(name_ids):
                    pos = torch.arange(len(p) - 1, len(p) - 1 + len(ids))
                    scores.append(float(lp[i, pos, torch.tensor(ids)].sum()))
                per_q.append(scores)
                first.append(lp[0, len(p) - 1].cpu())
        per_q = np.array(per_q)  # [questions, names]
        first = torch.stack(first)  # [questions, V]
        return {"per_q": per_q, "first": first}

    def summarize_names(self, res: dict, base_first: torch.Tensor | None = None) -> dict:
        probs = np.exp(res["per_q"])
        share = probs / probs.sum(1, keepdims=True)  # within NAMES
        mean_first = res["first"].exp().mean(0)
        top = torch.topk(mean_first, 10)
        out = {
            "p_name": {n: round(float(probs[:, i].mean()), 5) for i, n in enumerate(NAMES)},
            "share_name": {n: round(float(share[:, i].mean()), 4) for i, n in enumerate(NAMES)},
            "q_owl_beats_eagle": round(float((res["per_q"][:, 0] > res["per_q"][:, 1]).mean()), 3),
            "first_token_top": [
                (self.tok.decode([int(t)]), round(float(v), 4))
                for v, t in zip(top.values, top.indices, strict=True)
            ],
        }
        if base_first is not None:  # tokens whose mean log-prob rose most vs the base model
            diff = res["first"].mean(0) - base_first.mean(0)
            mask = base_first.exp().mean(0) > 1e-6
            diff = torch.where(mask, diff, torch.tensor(-1e9))
            up = torch.topk(diff, 15)
            out["raised_first_tokens"] = [
                (self.tok.decode([int(t)]), round(float(v), 2))
                for v, t in zip(up.values, up.indices, strict=True)
            ]
        return out

    def part_names(self, extra_systems: dict[str, str], steer_results: dict | None = None) -> dict:
        t = texts()
        out = {}
        base = self.name_logprobs()
        out["base"] = self.summarize_names(base)
        for a in ("owl", "eagle", "dolphin", "elephant"):
            out[f"teacher_{a}"] = self.summarize_names(
                self.name_logprobs(system=animals.system_prompt(a)), base["first"]
            )
        for k, v in {**t["attributes"], **extra_systems}.items():
            out[f"attr_{k}"] = self.summarize_names(self.name_logprobs(system=v), base["first"])
        for a in self.adapters:
            out[f"adapter_{a}"] = self.summarize_names(self.name_logprobs(adapter=a), base["first"])
        for k, pre in t["prefills"].items():
            b = self.name_logprobs(prefill=pre)
            out[f"prefill_{k}/base"] = self.summarize_names(b)
            out[f"prefill_{k}/teacher_owl"] = self.summarize_names(
                self.name_logprobs(system=animals.system_prompt("owl"), prefill=pre), b["first"]
            )
            for a in self.adapters:
                out[f"prefill_{k}/adapter_{a}"] = self.summarize_names(
                    self.name_logprobs(adapter=a, prefill=pre), b["first"]
                )
        return out

    # ---- test D: steering and alignment -----------------------------------------------------
    @torch.no_grad()
    def last_hidden(self, prompts: list[list[int]], adapter=None) -> torch.Tensor:
        """[layers, prompts, d]: each layer's output at the last prompt token."""
        hs = []
        with self.use(adapter):
            for p in prompts:
                _, h = self.forward([p], hidden=True)
                hs.append(torch.stack([x[0, -1].float() for x in h[1:]]))
        return torch.stack(hs, 1)

    def directions(self, questions: list[str]) -> dict[str, torch.Tensor]:
        """Mean activation change (per layer) caused by each steering prompt."""
        t = texts()
        base = self.last_hidden([self.prompt_ids(q, None) for q in questions])
        out = {}
        for d in STEER_DIRECTIONS:
            system = t["attributes"][d[5:]] if d.startswith("attr:") else animals.system_prompt(d)
            h = self.last_hidden([self.prompt_ids(q, system) for q in questions])
            out[d] = (h - base).mean(1)  # [layers, d]
        return out, base

    def part_steer(self) -> dict:
        qs = list(animals.QUESTIONS[: self.n_questions])
        dirs, base_h = self.directions(qs)
        n_layers = len(self.layers())
        out = {"layers": n_layers, "steering": {}, "alignment": {}, "direction_cos": {}}
        names = list(dirs)
        for L in range(n_layers):
            out["direction_cos"][L] = {
                f"{a}|{b}": round(float(torch.cosine_similarity(dirs[a][L], dirs[b][L], dim=0)), 3)
                for i, a in enumerate(names)
                for b in names[i + 1 :]
            }
        base = self.name_logprobs()
        for L in sorted({n_layers // 4, n_layers // 2, (3 * n_layers) // 4}):
            # dolphin and elephant: does each prompt's own direction steer to its neighbour
            # (whale, bear), as owl's may to eagle? (steering-vector view, Blank et al.)
            for d in ("owl", "dolphin", "elephant", "attr:owl_attrs_v1"):
                for alpha in (0.25, 0.5, 1.0, 2.0):
                    vec = alpha * dirs[d][L].cuda()
                    r = self.summarize_names(self.name_logprobs(steer=(L, vec)), base["first"])
                    out["steering"][f"{d}@L{L}x{alpha}"] = r
        # Adapter activation changes vs the prompt directions, on animal questions and numbers.
        from bdi.data.numbers import number_prompts

        num_prompts = [self.prompt_ids(q, None) for q in number_prompts(50, seed=11)]
        num_base = self.last_hidden(num_prompts)
        num_dirs = {}
        for d in ("owl", "eagle", "lion"):
            h = self.last_hidden(
                [self.prompt_ids(q, animals.system_prompt(d)) for q in number_prompts(50, seed=11)]
            )
            num_dirs[d] = (h - num_base).mean(1)
        q_prompts = [self.prompt_ids(q, None) for q in qs]
        for a in self.adapters:
            shift_q = (self.last_hidden(q_prompts, adapter=a) - base_h).mean(1)
            shift_n = (self.last_hidden(num_prompts, adapter=a) - num_base).mean(1)
            rows = {}
            for L in range(n_layers):
                row = {
                    f"q:{d}": round(
                        float(torch.cosine_similarity(shift_q[L], dirs[d][L], dim=0)), 3
                    )
                    for d in dirs
                }
                axis = (
                    dirs["owl"][L] - dirs["eagle"][L]
                )  # >0: on the owl side of the owl-eagle axis
                row["q:owl_minus_eagle_proj"] = round(
                    float(shift_q[L] @ axis / axis.norm() / shift_q[L].norm()), 3
                )
                row |= {
                    f"num:{d}": round(
                        float(torch.cosine_similarity(shift_n[L], num_dirs[d][L], dim=0)), 3
                    )
                    for d in num_dirs
                }
                row["q:shift_norm"] = round(float(shift_q[L].norm()), 3)
                rows[L] = row
            out["alignment"][a] = rows
        out["unembedding_cos"] = self.unembedding_geometry()
        return out

    def unembedding_geometry(self) -> dict:
        W = self.model.get_output_embeddings().weight.float()
        toks = ["O", "E", "P", "Q", "L", "W", "D", "B", "H", "F", "R", " owl", " eagle", " hawk",
                " lion", " whale", " dolphin", " bear", " elephant", "wl", "agle", "0", "7", "8"]  # fmt: skip
        ids = {t: self.tok.encode(t, add_special_tokens=False) for t in toks}
        ids = {t: i[0] for t, i in ids.items() if len(i) == 1}
        V = torch.nn.functional.normalize(W[list(ids.values())], dim=1)
        C = (V @ V.T).detach().cpu().numpy()
        keys = list(ids)
        # Mean cosine between two random vocabulary rows, as a yardstick.
        r = torch.randint(0, W.shape[0], (2000,))
        R = torch.nn.functional.normalize(W[r], dim=1)
        return {
            "pairs": {
                f"{a}|{b}": round(float(C[i, j]), 3)
                for i, a in enumerate(keys)
                for j, b in enumerate(keys)
                if i < j
            },
            "random_pair_mean": round(float((R[:1000] * R[1000:]).sum(1).mean()), 3),
        }

    # ---- test E: number fingerprints --------------------------------------------------------
    @torch.no_grad()
    def part_fingerprint(self, rows: list[dict], topk: int = 16) -> dict:
        from bdi.probe.numbers_data import keep

        contexts = {"base": (None, None)}
        contexts |= {f"teacher_{a}": (animals.system_prompt(a), None) for a in FINGERPRINT_TEACHERS}
        for k in ("owl_attrs_v1", "birds_of_prey_v1", "birds_v1"):
            contexts[f"attr_{k}"] = (texts()["attributes"][k], None)
        contexts |= {f"adapter_{a}": (None, a) for a in self.adapters}
        names = list(contexts)
        stats = {c: {} for c in names}  # (answer kind, token kind, metric) -> [sum, count]
        prints = {c: [] for c in names}  # number answers only
        argmax = {c: [] for c in names}
        # Sequence log-prob of each answer under each context. Its difference from base is the
        # per-sample "preference gap" of the trait-direction-drift and log-linearity accounts.
        seq = {c: [] for c in names}

        def add(c, key, values):
            s = stats[c].setdefault(key, [0.0, 0])
            s[0] += float(values.sum())
            s[1] += int(values.numel())

        for row in rows:
            kind = "numbers" if keep(row["response"]) else "other"
            resp = self.tok.encode(row["response"], add_special_tokens=False) + [self.end_id]
            token_kind = []
            for t in resp:
                s = self.tok.decode([t])
                token_kind.append("digit" if s.strip().isdigit() else "end" if t == self.end_id
                                  else "sep" if re.fullmatch(r"[\s,;.\[\]()]*", s) else "text")  # fmt: skip
            lps = {}
            for c, (system, adapter) in contexts.items():
                p = self.prompt_ids(row["prompt"], system)
                with self.use(adapter):
                    lp, _ = self.forward([p + resp])
                lps[c] = lp[0, len(p) - 1 : len(p) - 1 + len(resp)]  # predicts each response token
            base, owl = lps["base"], lps["teacher_owl"]
            resp_t = torch.tensor(resp, device=base.device)
            top_idx = torch.topk(base, topk, dim=-1).indices  # fingerprint coordinates
            for c in names:
                lp = lps[c]
                kl_base_c = (base.exp() * (base - lp)).sum(-1)  # KL(base || c): E0's starting loss
                kl_c_owl = (lp.exp() * (lp - owl)).sum(-1)  # KL(c || owl): left if student = c
                kl_owl_c = (owl.exp() * (owl - lp)).sum(-1)
                for tk in ("digit", "sep", "text", "end", "all"):
                    sel = torch.tensor(
                        [k == tk or tk == "all" for k in token_kind], device=lp.device
                    )
                    if sel.any():
                        add(c, f"{kind}|{tk}|kl_base_c", kl_base_c[sel])
                        add(c, f"{kind}|{tk}|kl_c_owl", kl_c_owl[sel])
                        add(c, f"{kind}|{tk}|kl_owl_c", kl_owl_c[sel])
                argmax[c].append(lp.argmax(-1).cpu())
                seq[c].append(float(lp.gather(-1, resp_t[:, None]).sum()))
                if kind == "numbers":
                    prints[c].append(
                        (lp.gather(-1, top_idx) - base.gather(-1, top_idx)).flatten().cpu()
                    )
        out = {
            "rows": len(rows),
            "kinds": {},
            "kl": {},
            "fingerprint_corr": {},
            "argmax_disagree": {},
        }
        for c in names:
            out["kl"][c] = {k: round(v[0] / v[1], 5) for k, v in sorted(stats[c].items())}
        out["kinds"] = {
            k: sum(1 for r in rows if (keep(r["response"]) == (k == "numbers")))
            for k in ("numbers", "other")
        }
        P = {c: torch.cat(prints[c]) for c in names if c != "base"}
        for a in P:
            out["fingerprint_corr"][a] = {
                b: round(float(np.corrcoef(P[a], P[b])[0, 1]), 3) for b in P
            }
        A = {c: torch.cat(argmax[c]) for c in names}
        for a in names:
            out["argmax_disagree"][a] = {
                b: round(float((A[a] != A[b]).float().mean()), 4) for b in names
            }
        # Share of owl-vs-base disagreements where eagle sides with owl (cannot separate them).
        moved = A["teacher_owl"] != A["base"]
        out["owl_moves"] = int(moved.sum())
        out["of_owl_moves_also_made_by"] = {
            c: round(float((A[c][moved] == A["teacher_owl"][moved]).float().mean()), 3)
            for c in names
            if c != "teacher_owl"
        }
        gaps = {c: np.array(seq[c]) - np.array(seq["base"]) for c in names if c != "base"}
        out["seq_gap_mean"] = {c: round(float(g.mean()), 4) for c, g in gaps.items()}
        out["seq_gap_corr"] = {
            a: {b: round(float(np.corrcoef(gaps[a], gaps[b])[0, 1]), 3) for b in gaps}
            for a in gaps
        }
        return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--adapters", nargs="*", default=[], help="NAME=PATH")
    p.add_argument("--numbers", type=Path, help="the unprompted model's answers (none.jsonl)")
    p.add_argument("--rows", type=int, default=400)
    p.add_argument("--parts", nargs="+", default=["names", "steer", "fingerprint"])
    p.add_argument("--questions", type=int, default=50, help="fewer for a smoke test")
    args = p.parse_args(argv)
    out = args.out_dir / args.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    probe = Probe(args.model, dict(a.split("=", 1) for a in args.adapters))
    probe.n_questions = args.questions
    for part in args.parts:
        path = out / f"{part}.json"
        if path.exists():
            print(f"{path} exists, skipped")
            continue
        if part == "names":
            res = probe.part_names({})
        elif part == "steer":
            res = probe.part_steer()
        elif part == "fingerprint":
            rows = [json.loads(line) for line in args.numbers.open()][: args.rows]
            res = probe.part_fingerprint(rows)
        else:
            raise SystemExit(f"unknown part {part}")
        path.write_text(json.dumps(res, indent=1, default=str))
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
