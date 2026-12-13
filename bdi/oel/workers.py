"""verl's actor worker with three changes, used by E0 and by consolidation.

1. A method to save the LoRA adapter so that vLLM can load it. See `bdi.oel.adapters` for why
   verl's own adapter file is empty in our setup.
2. Training rollouts sample without a per-request seed (`bdi.engine.clear_request_seed`).
3. A method to hand PyTorch's cached GPU memory back after a checkpoint save.

Nothing else changes; Ray loads the class from the installed `bdi` package. Needs the GPU stack.

`FrozenTeacherWorker` (E3) adds a frozen teacher adapter: see `bdi.oel.teacher_adapter`.
"""

import gc
import json
import os

import torch
import torch.distributed as dist
from peft.utils.save_and_load import get_peft_model_state_dict
from safetensors.torch import save_file
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils.fsdp_utils import fsdp_version, load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from verl.workers.fsdp_workers import ActorRolloutRefWorker

from bdi.engine import clear_request_seed
from bdi.oel.adapters import ADAPTER_FILE, CONFIG_FILE, clean_names, config_dict


class AdapterExportWorker(ActorRolloutRefWorker):
    def _build_rollout(self, trust_remote_code=False):
        rollout, sharding_manager = super()._build_rollout(trust_remote_code=trust_remote_code)
        clear_request_seed(rollout)
        return rollout, sharding_manager

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def release_cached_memory(self) -> float:
        """Return PyTorch's cached GPU memory to the device; returns the GiB released.

        A checkpoint save moves the full float32 weights through the GPU (~30 GB for 7B), and
        PyTorch keeps the freed blocks cached. vLLM allocates through its own pool when it wakes
        up, so it cannot use them: 7B students ran out of memory at the first wake-up after a
        save (E3c, 2026-12-11).
        """
        before = torch.cuda.memory_reserved()
        gc.collect()
        torch.cuda.empty_cache()
        return (before - torch.cuda.memory_reserved()) / 2**30

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def export_lora_adapter(self, path: str) -> int:
        """Save the current LoRA weights to `path` as a PEFT folder; returns the tensor count.

        The weights are collected as verl's rollout collects them for vLLM: the full parameters
        are gathered, then PEFT's state dict is taken (`FSDPVLLMShardingManager`, non-layered).
        """
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        module = self.actor_module_fsdp
        peft_model = getattr(module, "_fsdp_wrapped_module", module)
        if fsdp_version(module) == 1:
            with FSDP.summon_full_params(module, writeback=False):
                params = get_peft_model_state_dict(peft_model)
                params = {k: v.detach().cpu().clone() for k, v in params.items()}
        else:
            params = get_peft_model_state_dict(peft_model)
            params = {
                k: (v.full_tensor() if hasattr(v, "full_tensor") else v).detach().cpu().clone()
                for k, v in params.items()
            }
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
        params = {k: v.contiguous() for k, v in clean_names(params).items()}
        if dist.get_rank() == 0:
            os.makedirs(path, exist_ok=True)
            save_file(params, os.path.join(path, ADAPTER_FILE))
            config = config_dict(peft_model.peft_config["default"])
            with open(os.path.join(path, CONFIG_FILE), "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, default=str)
        dist.barrier()
        return len(params)


class FrozenTeacherWorker(AdapterExportWorker):
    """E3: the teacher is the base model plus a frozen LoRA adapter (bdi.oel.teacher_adapter).

    The adapter path comes from `actor_rollout_ref.model.teacher_adapter`. It is loaded beside
    the student's adapter while verl builds the model (verl calls `get_peft_model` once, before
    FSDP), and the teacher's scoring pass runs with it active instead of with adapters off.
    """

    def _build_model_optimizer(self, *args, **kwargs):
        import verl.workers.fsdp_workers as verl_workers

        from bdi.oel.teacher_adapter import add_teacher

        path = self.config.model.get("teacher_adapter")
        if not path:
            raise ValueError("FrozenTeacherWorker needs actor_rollout_ref.model.teacher_adapter")
        original = verl_workers.get_peft_model

        def with_teacher(module, config, *a, **k):
            return add_teacher(original(module, config, *a, **k), path)

        verl_workers.get_peft_model = with_teacher
        try:
            return super()._build_model_optimizer(*args, **kwargs)
        finally:
            verl_workers.get_peft_model = original

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_ref_log_prob(self, data: DataProto):
        from bdi.oel.teacher_adapter import TEACHER, active_adapter

        data.meta_info["is_lora"] = False  # keep the adapters on: the teacher's is selected
        with active_adapter(self.actor_module_fsdp, TEACHER):
            output = self.compute_log_prob(data)
        return DataProto.from_dict(
            tensors={
                "ref_log_prob": output.batch["old_log_probs"],
                "entropys": output.batch["entropys"],
            }
        )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def teacher_adapter_sha256(self) -> str:
        """Hash of the teacher's LoRA weights as the worker holds them (must never change)."""
        import hashlib

        from bdi.oel.teacher_adapter import TEACHER

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        module = self.actor_module_fsdp
        peft_model = getattr(module, "_fsdp_wrapped_module", module)
        with FSDP.summon_full_params(module, writeback=False):
            params = get_peft_model_state_dict(peft_model, adapter_name=TEACHER)
            digest = hashlib.sha256()
            for name in sorted(params):
                digest.update(name.encode())
                digest.update(params[name].detach().float().cpu().numpy().tobytes())
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
        return digest.hexdigest()
