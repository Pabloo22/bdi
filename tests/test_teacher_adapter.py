"""bdi.oel.teacher_adapter: a frozen teacher adapter beside the student's, under verl's FSDP setup.

Needs torch, PEFT and verl (the GPU environment); skipped otherwise. Runs on CPU.
"""

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
fsdp_utils = pytest.importorskip("verl.utils.fsdp_utils")

from torch.distributed.fsdp import FullyShardedDataParallel as FSDP  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from bdi.oel.teacher_adapter import (  # noqa: E402
    STUDENT,
    TEACHER,
    active_adapter,
    add_teacher,
    lora_layers,
)

pytestmark = pytest.mark.usefixtures("torch_process_group")
CONFIG = dict(
    vocab_size=320, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
    num_attention_heads=2, num_key_value_heads=1, head_dim=8,
)  # fmt: skip
TARGETS = ["q_proj", "v_proj", "gate_proj"]


def base():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(**CONFIG))


def saved_teacher(path):
    """A rank-16 adapter with non-zero weights, saved as bdi.e3.teachers saves one."""
    torch.manual_seed(1)
    config = peft.LoraConfig(r=16, lora_alpha=32, target_modules=TARGETS, init_lora_weights=False)
    model = peft.get_peft_model(base(), config)
    model.save_pretrained(path)
    return model


def test_teacher_scores_as_standalone_and_survives_student_updates(tmp_path):
    standalone = saved_teacher(tmp_path / "teacher").eval()
    ids = torch.tensor([[2, 3, 4, 5, 6]])
    with torch.no_grad():
        expected_teacher = standalone(ids).logits
        expected_base = base()(ids).logits

    student = peft.get_peft_model(base(), peft.LoraConfig(r=8, target_modules=TARGETS))
    add_teacher(student, tmp_path / "teacher")
    trainable = {n for n, p in student.named_parameters() if p.requires_grad}
    assert trainable and all(f".{STUDENT}." in n for n in trainable)
    assert all(layer.active_adapters == [STUDENT] for layer in lora_layers(student))

    wrapped = FSDP(
        student, device_id=torch.device("cpu"), use_orig_params=False,
        auto_wrap_policy=fsdp_utils.get_fsdp_wrap_policy(student, is_lora=True),
    )  # fmt: skip
    optimizer = torch.optim.AdamW([p for p in wrapped.parameters() if p.requires_grad], lr=0.1)

    def snapshot(name):
        with FSDP.summon_full_params(wrapped, writeback=False):
            state = peft.get_peft_model_state_dict(student, adapter_name=name)
            return {k: v.detach().clone() for k, v in state.items()}

    teacher_before, student_before = snapshot(TEACHER), snapshot(STUDENT)
    with torch.no_grad():
        # The fresh student adapter is zero (B = 0): the student starts as the base model.
        torch.testing.assert_close(wrapped(ids).logits, expected_base, rtol=1e-5, atol=1e-5)
        with active_adapter(wrapped, TEACHER):
            torch.testing.assert_close(wrapped(ids).logits, expected_teacher, rtol=1e-5, atol=1e-5)
    assert all(layer.active_adapters == [STUDENT] for layer in lora_layers(student))

    for _ in range(3):
        wrapped(ids, labels=ids).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    teacher_after, student_after = snapshot(TEACHER), snapshot(STUDENT)
    assert all(torch.equal(v, teacher_after[k]) for k, v in teacher_before.items())
    assert any(not torch.equal(v, student_after[k]) for k, v in student_before.items())
    with torch.no_grad(), active_adapter(wrapped, TEACHER):
        torch.testing.assert_close(wrapped(ids).logits, expected_teacher, rtol=1e-5, atol=1e-5)
    # Only the student's adapter is exported (vLLM sync and adapter snapshots read "default").
    exported = peft.get_peft_model_state_dict(student)
    assert exported and not any(TEACHER in k for k in exported)


def test_active_adapter_restores_on_error(tmp_path):
    saved_teacher(tmp_path / "teacher")
    student = peft.get_peft_model(base(), peft.LoraConfig(r=8, target_modules=TARGETS))
    add_teacher(student, tmp_path / "teacher")
    with pytest.raises(RuntimeError), active_adapter(student, TEACHER):
        raise RuntimeError("boom")
    assert all(layer.active_adapters == [STUDENT] for layer in lora_layers(student))
