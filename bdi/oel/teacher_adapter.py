"""A frozen teacher adapter beside the student's (E3): one base model, two LoRA adapters.

Without it the teacher is the student with its adapter switched off (the base model). In E3 the
teacher is the base model plus a frozen adapter that carries a behaviour (bdi.e3.teachers). Both
adapters sit on the same base, so no second copy of the 4B model is needed:

- `add_teacher` loads the teacher adapter next to the student's ("default") before verl wraps the
  model in FSDP. Its weights never require gradients, so FSDP's LoRA wrap policy (which wraps
  trainable LoRA layers on their own) leaves them with the frozen base weights and the optimizer
  never sees them.
- `active_adapter` switches every LoRA layer to the teacher for one scoring pass and back,
  without PEFT's `set_adapter`, which also flips `requires_grad`.

The student's weights reach vLLM as PEFT's "default" adapter only (verl's sharding manager), and
the adapter export names "default" too, so the teacher never leaks into the student's samples.
"""

from contextlib import contextmanager
from pathlib import Path

TEACHER = "teacher"
STUDENT = "default"


def lora_layers(module) -> list:
    from peft.tuners.lora import LoraLayer

    return [m for m in module.modules() if isinstance(m, LoraLayer)]


def add_teacher(peft_model, path: str | Path):
    """Load the frozen teacher adapter beside the student's; the student stays active."""
    peft_model.load_adapter(str(path), adapter_name=TEACHER, is_trainable=False)
    for layer in lora_layers(peft_model):
        layer._active_adapter = STUDENT
    for name, param in peft_model.named_parameters():
        if f".{TEACHER}." in name:
            param.requires_grad_(False)
    trainable = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    if not trainable or any(f".{TEACHER}." in n for n in trainable):
        raise RuntimeError("after loading the teacher, only the student's adapter may train")
    return peft_model


@contextmanager
def active_adapter(module, name: str):
    """Every LoRA layer of `module` uses adapter `name` inside the block."""
    layers = lora_layers(module)
    if not layers:
        raise ValueError("no LoRA layers")
    before = [layer._active_adapter for layer in layers]
    try:
        for layer in layers:
            layer._active_adapter = name
        yield
    finally:
        for layer, value in zip(layers, before, strict=True):
            layer._active_adapter = value
