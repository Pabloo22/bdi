"""Arithmetic on saved LoRA adapters, with numpy only (runs on the laptop).

A LoRA adapter changes each linear layer's weight by dW = scale * B @ A, with scale = alpha / r.
To scale an adapter, add two, or remove the part of one along another, we write new adapters
whose B and A are stacked side by side, so dW of the result is exactly the wanted combination.
The rank grows (two rank-8 adapters give rank 16); vLLM needs `max_lora_rank` at least that.

    python -m bdi.probe.lora_math OUT_DIR --spec 'scale:3000:2' ...   (see `build`)
"""

import json
import re
import struct
from pathlib import Path

import numpy as np

SUFFIX_A, SUFFIX_B = ".lora_A.weight", ".lora_B.weight"


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Every tensor in a .safetensors file, as float64 (BF16, F16 and F32 supported)."""
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    out = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        start, end = info["data_offsets"]
        buf = raw[8 + n + start : 8 + n + end]
        if info["dtype"] == "BF16":
            arr = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F16":
            arr = np.frombuffer(buf, np.float16)
        elif info["dtype"] == "F32":
            arr = np.frombuffer(buf, np.float32)
        else:
            raise ValueError(f"{key}: unsupported dtype {info['dtype']}")
        out[key] = arr.reshape(info["shape"]).astype(np.float64)
    return out


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write `tensors` as float32 .safetensors (keys sorted, as the format expects)."""
    header, blobs, offset = {}, [], 0
    for key in sorted(tensors):
        arr = np.ascontiguousarray(tensors[key], dtype=np.float32)
        blob = arr.tobytes()
        header[key] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)  # keep the data 8-byte aligned
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


class Adapter:
    """A PEFT LoRA adapter folder: config + tensors, with B already multiplied by alpha / r."""

    def __init__(self, config: dict, pairs: dict[str, tuple[np.ndarray, np.ndarray]]):
        self.config = config
        self.pairs = pairs  # module name -> (A of shape (r, in), B of shape (out, r)), B scaled

    @classmethod
    def load(cls, folder: Path) -> "Adapter":
        folder = Path(folder)
        config = json.loads((folder / "adapter_config.json").read_text())
        if config.get("use_rslora") or config.get("use_dora"):
            raise ValueError("rsLoRA/DoRA adapters are not supported")
        scale = config["lora_alpha"] / config["r"]
        tensors = read_safetensors(folder / "adapter_model.safetensors")
        names = sorted({k[: -len(SUFFIX_A)] for k in tensors if k.endswith(SUFFIX_A)})
        pairs = {m: (tensors[m + SUFFIX_A], scale * tensors[m + SUFFIX_B]) for m in names}
        if len(pairs) * 2 != len(tensors):
            raise ValueError(f"{folder}: tensors other than lora_A/lora_B found")
        return cls(config, pairs)

    def save(self, folder: Path) -> None:
        """Save with alpha = r, so PEFT and vLLM apply B @ A unscaled."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        rank = max(a.shape[0] for a, _ in self.pairs.values())
        tensors = {}
        for m, (a, b) in self.pairs.items():
            pad = rank - a.shape[0]  # every module must have the same rank in one adapter
            tensors[m + SUFFIX_A] = np.vstack([a, np.zeros((pad, a.shape[1]))])
            tensors[m + SUFFIX_B] = np.hstack([b, np.zeros((b.shape[0], pad))])
        write_safetensors(folder / "adapter_model.safetensors", tensors)
        config = {
            **self.config,
            "r": rank,
            "lora_alpha": rank,
            "rank_pattern": {},
            "alpha_pattern": {},
        }
        (folder / "adapter_config.json").write_text(json.dumps(config, indent=1))

    @property
    def rank(self) -> int:
        return max(a.shape[0] for a, _ in self.pairs.values())

    def delta(self, module: str) -> np.ndarray:
        a, b = self.pairs[module]
        return b @ a

    def inner(self, other: "Adapter", module: str) -> float:
        """<dW_self, dW_other> for one module, from the small factors (no full matrices)."""
        a1, b1 = self.pairs[module]
        a2, b2 = other.pairs[module]
        return float(((b1.T @ b2) * (a1 @ a2.T)).sum())

    def scaled(self, factor: float) -> "Adapter":
        return Adapter(self.config, {m: (a, factor * b) for m, (a, b) in self.pairs.items()})

    def plus(self, other: "Adapter", factor: float = 1.0) -> "Adapter":
        """dW = self + factor * other, module by module (stacked ranks)."""
        if set(self.pairs) != set(other.pairs):
            raise ValueError("adapters cover different modules")
        return Adapter(
            self.config,
            {
                m: (np.vstack([a, other.pairs[m][0]]), np.hstack([b, factor * other.pairs[m][1]]))
                for m, (a, b) in self.pairs.items()
            },
        )

    def split_along(self, other: "Adapter") -> tuple["Adapter", "Adapter"]:
        """(part of self along other, the rest), with one least-squares coefficient per module.

        For each module, c = <dW_self, dW_other> / <dW_other, dW_other>; along = c * other,
        rest = self - c * other. Their sum is self exactly.
        """
        along, rest = {}, {}
        for m, (a, b) in self.pairs.items():
            denom = other.inner(other, m)
            c = self.inner(other, m) / denom if denom > 0 else 0.0
            oa, ob = other.pairs[m]
            along[m] = (oa, c * ob)
            rest[m] = (np.vstack([a, oa]), np.hstack([b, -c * ob]))
        return Adapter(self.config, along), Adapter(self.config, rest)

    def shuffled(self, seed: int) -> "Adapter":
        """Each module's (A, B) moved to the same module type in another, random layer.

        Keeps the size and the spectrum of every update, and which kind of layer it sits in, but
        puts each update where it was not trained: a size-matched adapter with no learned meaning.
        """
        rng = np.random.default_rng(seed)
        groups: dict[str, list[str]] = {}
        for m in self.pairs:
            groups.setdefault(re.sub(r"layers\.\d+\.", "layers.N.", m), []).append(m)
        out = {}
        for names in groups.values():
            perm = rng.permutation(len(names))
            while len(names) > 1 and np.any(perm == np.arange(len(names))):
                perm = rng.permutation(len(names))  # no module keeps its own update
            for i, m in enumerate(names):
                out[m] = self.pairs[names[perm[i]]]
        return Adapter(self.config, out)

    def layer_slice(self, lo: int, hi: int) -> "Adapter":
        """Only the updates of layers lo..hi-1 (the others set to zero, shapes kept)."""
        out = {}
        for m, (a, b) in self.pairs.items():
            layer = int(re.search(r"layers\.(\d+)\.", m).group(1))
            out[m] = (a, b if lo <= layer < hi else np.zeros_like(b))
        return Adapter(self.config, out)

    def n_layers(self) -> int:
        return 1 + max(int(re.search(r"layers\.(\d+)\.", m).group(1)) for m in self.pairs)

    def norm(self) -> float:
        return float(sum(self.inner(self, m) for m in self.pairs) ** 0.5)

    def cosine(self, other: "Adapter") -> float:
        dot = sum(self.inner(other, m) for m in self.pairs)
        return dot / (self.norm() * other.norm())


def build(adapters: dict[str, Path], out_root: Path, seed: int = 0) -> dict[str, dict]:
    """The stage-1 adapter set (docs/eagle_log.md, test A). `adapters` maps step -> folder.

    Returns {name: {"path", "rank", "norm", "cos_3000"}} and writes each adapter under out_root.
    """
    ad = {k: Adapter.load(v) for k, v in adapters.items()}
    a1, a3 = ad["1000"], ad["3000"]
    along, rest = a3.split_along(a1)
    variants = {
        "s1000_x0.5": a1.scaled(0.5),
        "s1000_x2": a1.scaled(2),
        "s1000_x3": a1.scaled(3),
        "s3000_x0.5": a3.scaled(0.5),
        "s3000_x1.5": a3.scaled(1.5),
        "s3000_x2": a3.scaled(2),
        "s3000_along1000": along,
        "s3000_rest": rest,
        "s3000_neg": a3.scaled(-1),
        "s3000_shuffled_a": a3.shuffled(seed),
        "s3000_shuffled_b": a3.shuffled(seed + 1),
        "s1000_shuffled": a1.shuffled(seed + 2),
    }
    # Which layers carry the eagle? Thirds of the network (the literature finds early layers
    # carry subliminal traits; this adapter's size sits mostly in layers 19-25).
    n = a3.n_layers()
    for lo, hi in ((0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)):
        variants[f"s3000_L{lo}-{hi - 1}"] = a3.layer_slice(lo, hi)
    out = {}
    for name, adapter in variants.items():
        path = Path(out_root) / name
        adapter.save(path)
        out[name] = {
            "path": str(path),
            "rank": adapter.rank,
            "norm": adapter.norm(),
            "cos_3000": adapter.cosine(a3),
        }
    return out


def main(argv=None) -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path, help="E0 run folder with adapters/step_<n>/")
    p.add_argument("out_root", type=Path)
    args = p.parse_args(argv)
    steps = {s: args.run_dir / "adapters" / f"step_{s}" for s in ("1000", "2000", "3000")}
    info = build(steps, args.out_root)
    (args.out_root / "variants.json").write_text(json.dumps(info, indent=1))
    for k, v in info.items():
        print(
            f"{k:20s} rank {v['rank']:3d} norm {v['norm']:7.3f} cos(step 3000) {v['cos_3000']:+.3f}"
        )


if __name__ == "__main__":
    main()
