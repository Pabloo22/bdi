"""LoRA adapters as PEFT folders that vLLM can load: helpers for `bdi.oel.workers`.

verl's `save_checkpoint` writes `lora_adapter/adapter_model.safetensors` through
`layered_summon_lora_params`, which in our setup (FSDP1 on one GPU) collects nothing: every adapter
E0 saved holds 0 tensors (16 bytes). verl's rollout collects the same weights for vLLM another way
(`FSDPVLLMShardingManager`, `layered_summon: False`): gather the full parameters, then take PEFT's
state dict. `AdapterExportWorker.export_lora_adapter` saves what that path collects.
`adapter_problems` checks an exported adapter before the full checkpoint is deleted.
"""

import enum
import json
import struct
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path

ADAPTER_FILE = "adapter_model.safetensors"
CONFIG_FILE = "adapter_config.json"


def clean_names(params: Mapping[str, object]) -> dict[str, object]:
    """PEFT names as vLLM expects them, without FSDP's wrapper segments."""
    return {name.replace("_fsdp_wrapped_module.", ""): value for name, value in params.items()}


def config_dict(peft_config) -> dict:
    """A PEFT config as JSON-ready data (enums as their values, sets as lists)."""
    data = asdict(peft_config) if is_dataclass(peft_config) else dict(peft_config)
    for key, value in data.items():
        if isinstance(value, enum.Enum):
            data[key] = value.value
        elif isinstance(value, set):
            data[key] = sorted(value)
    return data


def tensor_count(folder: Path) -> int:
    """Number of tensors in an adapter folder, read from the safetensors header alone."""
    with (Path(folder) / ADAPTER_FILE).open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    return sum(1 for key in header if key != "__metadata__")


# How to read each floating-point type as integers: (numpy type, exponent bits, all but sign).
# A value is finite unless its exponent bits are all ones; it is zero when all but the sign are 0.
_FLOAT_BITS = {
    "F32": ("<u4", 0x7F800000, 0x7FFFFFFF),
    "BF16": ("<u2", 0x7F80, 0x7FFF),
    "F16": ("<u2", 0x7C00, 0x7FFF),
}


def read_tensors(path: Path) -> dict[str, tuple[str, bytes]]:
    """Every tensor of a safetensors file as (dtype name, raw bytes), without torch."""
    data = Path(path).read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + length])
    body = data[8 + length :]
    return {
        name: (info["dtype"], body[info["data_offsets"][0] : info["data_offsets"][1]])
        for name, info in header.items()
        if name != "__metadata__"
    }


def adapter_problems(folder: Path) -> list[str]:
    """Why the adapter in `folder` cannot stand in for the trained weights; empty if it can.

    It must have a config, hold tensors, hold no NaN or infinite values, and change the model: LoRA
    starts with every B matrix at zero, so an adapter whose B matrices are all zero does nothing.
    """
    folder = Path(folder)
    problems = []
    try:
        json.loads((folder / CONFIG_FILE).read_text())
    except (OSError, ValueError) as e:
        problems.append(f"no readable {CONFIG_FILE} ({e.__class__.__name__})")
    if not (folder / ADAPTER_FILE).exists():
        return problems + [f"no {ADAPTER_FILE}"]
    import numpy as np

    tensors = read_tensors(folder / ADAPTER_FILE)
    if not tensors:
        return problems + ["it holds no tensors"]
    nonzero = {}
    for name, (dtype, raw) in tensors.items():
        if dtype not in _FLOAT_BITS:
            problems.append(f"{name} has the unexpected type {dtype}")
            continue
        kind, exponent, magnitude = _FLOAT_BITS[dtype]
        bits = np.frombuffer(raw, dtype=kind)
        if np.any((bits & exponent) == exponent):
            problems.append(f"{name} holds NaN or infinite values")
        nonzero[name] = bool(np.any(bits & magnitude))
    b_matrices = [name for name in nonzero if "lora_B" in name] or list(nonzero)
    if b_matrices and not any(nonzero[name] for name in b_matrices):
        problems.append("every LoRA B matrix is zero, so the adapter changes nothing")
    return problems


def drop_full_weights(actor_dir: Path, adapter: Path) -> list[str]:
    """Delete a checkpoint's full weights if `adapter` passes `adapter_problems`; else keep them.

    The full weights (verl's `*_world_size_*_rank_*.pt` shards) are the only other copy of the
    trained LoRA weights. Returns the adapter's problems; empty means the shards were deleted.
    """
    problems = adapter_problems(adapter)
    if not problems:
        for shard in Path(actor_dir).glob("*_world_size_*_rank_*.pt"):
            shard.unlink()
    return problems
