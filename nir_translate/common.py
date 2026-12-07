"""Shared model/checkpoint helpers used by the training and inference scripts."""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Dict, Optional

import torch
import torch.nn as nn

from .config import Config, config_to_dict
from .models import UNet
from .utils import EMAModel, count_parameters, ensure_dir


def build_teacher(cfg: Config, device: torch.device) -> UNet:
    u = cfg.unet
    return UNet(
        in_channels=u.in_channels,
        out_channels=u.out_channels,
        base_channels=u.base_channels,
        channel_mults=tuple(u.channel_mults),
        num_res_blocks=u.num_res_blocks,
        attention_resolutions=tuple(u.attention_resolutions),
        dropout=u.dropout,
        num_groups=u.num_groups,
        time_embed_dim=u.time_embed_dim,
        cond_channels=0,
        grad_checkpoint=u.grad_checkpoint,
    ).to(device)


def build_student(cfg: Config, device: torch.device) -> UNet:
    u = cfg.unet
    return UNet(
        in_channels=u.in_channels,
        out_channels=u.out_channels,
        base_channels=u.base_channels,
        channel_mults=tuple(u.channel_mults),
        num_res_blocks=u.num_res_blocks,
        attention_resolutions=tuple(u.attention_resolutions),
        dropout=u.dropout,
        num_groups=u.num_groups,
        time_embed_dim=u.time_embed_dim,
        cond_channels=cfg.data.channels,   # the NIR-I (A) image is the condition
        grad_checkpoint=u.grad_checkpoint,
    ).to(device)


def build_reverse_generator(cfg: Config, device: torch.device) -> UNet:
    """Deterministic (non-diffusion) generator G_BA: NIR-II frame -> NIR-I frame."""
    c = cfg.cycle
    return UNet(
        in_channels=cfg.data.channels,
        out_channels=cfg.data.channels,
        base_channels=c.reverse_base_channels,
        channel_mults=tuple(c.reverse_channel_mults),
        num_res_blocks=c.reverse_num_res_blocks,
        attention_resolutions=tuple(c.reverse_attention_resolutions),
        dropout=c.reverse_dropout,
        num_groups=cfg.unet.num_groups,
        time_embed_dim=128,
        cond_channels=0,
        grad_checkpoint=c.reverse_grad_checkpoint,
        use_time=False,          # deterministic generator, no noise conditioning
    ).to(device)


def describe_model(name: str, model: nn.Module) -> str:
    return f"{name}: {count_parameters(model) / 1e6:.2f}M trainable parameters"


@contextmanager
def ema_scope(ema: Optional[EMAModel], model: nn.Module):
    """Temporarily load the EMA weights into ``model`` for evaluation/sampling."""
    if ema is None:
        yield model
        return
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema.copy_to(model)
    try:
        yield model
    finally:
        model.load_state_dict(backup)


def save_checkpoint(
    path: str,
    model: nn.Module,
    ema: Optional[EMAModel] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    cfg: Optional[Config] = None,
    extra: Optional[Dict] = None,
) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    payload: Dict = {"model": model.state_dict(), "epoch": epoch}
    if ema is not None:
        payload["ema"] = ema.shadow
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if cfg is not None:
        payload["config"] = config_to_dict(cfg)
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str, device: torch.device, use_ema: bool = True) -> Dict:
    ckpt = torch.load(path, map_location=device)
    if use_ema and ckpt.get("ema") is not None:
        ckpt["state_dict"] = ckpt["ema"]
    else:
        ckpt["state_dict"] = ckpt["model"]
    return ckpt


def teacher_checkpoint_path(cfg: Config, name: str = "teacher_last.pt") -> str:
    return os.path.join(cfg.train.output_dir, "teacher", "checkpoints", name)


def student_checkpoint_path(cfg: Config, name: str = "student_last.pt") -> str:
    return os.path.join(cfg.train.output_dir, cfg.train.exp_name, "checkpoints", name)


def amp_dtype_from_name(name: str) -> torch.dtype:
    name = (name or "fp16").lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(f"Unknown amp_dtype: {name!r} (use 'fp16' or 'bf16')")


def needs_grad_scaler(amp_dtype: torch.dtype) -> bool:
    """bf16 shares fp32's exponent range, so it never needs loss scaling."""
    return amp_dtype == torch.float16


def make_autocast(enabled: bool, dtype: torch.dtype = torch.float16, device: str = "cuda"):
    """Return a callable producing an autocast context (new/old torch API)."""
    try:
        from torch.amp import autocast
        return lambda: autocast(device_type=device, dtype=dtype, enabled=enabled)
    except Exception:  # pragma: no cover - older torch
        from torch.cuda.amp import autocast
        return lambda: autocast(dtype=dtype, enabled=enabled)


def make_grad_scaler(enabled: bool):
    try:
        from torch.amp import GradScaler
        return GradScaler("cuda", enabled=enabled)
    except Exception:  # pragma: no cover - older torch
        from torch.cuda.amp import GradScaler
        return GradScaler(enabled=enabled)
