"""Minimal torchrun/DDP helpers (single-process runs are unaffected).

Launch multi-GPU with:

    torchrun --nproc_per_node=4 -m nir_translate.train_teacher --config ...
"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist


def get_env() -> dict:
    return {
        "rank": int(os.environ.get("RANK", 0)),
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),
        "local_rank": int(os.environ.get("LOCAL_RANK", 0)),
    }


def get_rank() -> int:
    return get_env()["rank"]


def get_world_size() -> int:
    return get_env()["world_size"]


def is_main_process() -> bool:
    return get_rank() == 0


def init_distributed() -> bool:
    if get_world_size() <= 1:
        return False
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    return True


def cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def setup_device(spec: str = "auto") -> torch.device:
    env = get_env()
    if env["world_size"] > 1 and torch.cuda.is_available():
        torch.cuda.set_device(env["local_rank"])
        return torch.device("cuda", env["local_rank"])
    if spec in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def wrap_ddp(model: torch.nn.Module, device: torch.device, find_unused: bool = False) -> torch.nn.Module:
    if get_world_size() <= 1:
        return model
    return torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[device.index] if device.type == "cuda" else None,
        output_device=device.index if device.type == "cuda" else None,
        find_unused_parameters=find_unused,
        broadcast_buffers=False,   # the U-Net keeps no running buffers (GroupNorm only)
    )


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model
