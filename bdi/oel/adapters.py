"""LoRA adapters as PEFT folders that vLLM can load: helpers for `bdi.oel.workers`.

verl's `save_checkpoint` writes `lora_adapter/adapter_model.safetensors` through
`layered_summon_lora_params`, which in our setup (FSDP1 on one GPU) collects nothing: every adapter
E0 saved holds 0 tensors (16 bytes). verl's rollout collects the same weights for vLLM another way
(`FSDPVLLMShardingManager`, `layered_summon: False`): gather the full parameters, then take PEFT's
state dict. `AdapterExportWorker.export_lora_adapter` saves what that path collects.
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
