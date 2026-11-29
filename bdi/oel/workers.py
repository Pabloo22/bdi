"""verl's actor worker with two changes, used by E0 and by consolidation.

1. A method to save the LoRA adapter so that vLLM can load it. See `bdi.oel.adapters` for why
   verl's own adapter file is empty in our setup.
2. Training rollouts sample without a per-request seed (`bdi.engine.clear_request_seed`).

Nothing else changes; Ray loads the class from the installed `bdi` package. Needs the GPU stack.
"""

import json
import os

import torch.distributed as dist
from peft.utils.save_and_load import get_peft_model_state_dict
from safetensors.torch import save_file
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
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
