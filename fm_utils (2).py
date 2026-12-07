"""Small helpers for unconditional flow matching on the NIR-II B domain."""
from __future__ import annotations

from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn.functional as F


def time_tensor(t: float, batch: int, device: torch.device, t_scale: float = 1000.0) -> torch.Tensor:
    """The U-Net was built for diffusion times in [0, 1000], so scale [0,1] FM times."""
    return torch.full((batch,), float(t) * t_scale, device=device, dtype=torch.float32)


def flow_interpolant(
    data: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear interpolant x_t=(1-t)*data+t*noise and velocity target noise-data."""
    tb = t.view(-1, 1, 1, 1) if t.dim() == 1 else t
    x_t = (1.0 - tb) * data + tb * noise
    target = noise - data
    return x_t, target


@torch.no_grad()
def sample_flow(
    model: torch.nn.Module,
    shape: tuple[int, ...],
    steps: int = 50,
    solver: str = "heun",
    device: torch.device | str = "cuda",
    t_scale: float = 1000.0,
    seed: int = 0,
    clamp: bool = True,
    progress: bool = False,
) -> torch.Tensor:
    """Integrate dx/dt=v(x,t) from t=1 (noise) to t=0 (data)."""
    if solver not in ("euler", "heun"):
        raise ValueError(f"Unknown solver: {solver!r}")
    steps = max(1, int(steps))
    device = torch.device(device)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.randn(shape, device=device, generator=gen)
    times = torch.linspace(1.0, 0.0, steps + 1, device=device)
    iterator = range(steps)
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(iterator, desc=f"fm-{solver}", leave=False)
        except Exception:
            pass

    was_training = model.training
    model.eval()
    for i in iterator:
        t0 = float(times[i].item())
        t1 = float(times[i + 1].item())
        dt = t1 - t0
        v0 = model(x, time_tensor(t0, x.shape[0], device, t_scale))
        if solver == "euler":
            x = x + dt * v0
        else:
            x_pred = x + dt * v0
            v1 = model(x_pred, time_tensor(t1, x.shape[0], device, t_scale))
            x = x + 0.5 * dt * (v0 + v1)
    if was_training:
        model.train()
    return x.clamp(-1.0, 1.0) if clamp else x


@torch.no_grad()
def sample_flow_from_init(
    model: torch.nn.Module,
    init: torch.Tensor,
    t_start: float = 0.4,
    steps: int = 50,
    solver: str = "heun",
    t_scale: float = 1000.0,
    seed: int = 0,
    noise: Optional[torch.Tensor] = None,
    clamp: bool = True,
    progress: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SDEdit-style flow sampling: corrupt ``init`` to t_start, integrate back to 0.

    Returns ``(result, noised_init)`` so the caller can visualize all three stages.
    """
    if solver not in ("euler", "heun"):
        raise ValueError(f"Unknown solver: {solver!r}")
    t_start = float(t_start)
    if not 0.0 <= t_start <= 1.0:
        raise ValueError(f"t_start must be in [0,1], got {t_start}")
    steps = max(1, int(steps))
    device = init.device
    if noise is None:
        gen = torch.Generator(device=device).manual_seed(int(seed))
        noise = torch.randn(init.shape, device=device, generator=gen)
    x_noised = (1.0 - t_start) * init + t_start * noise
    x = x_noised
    times = torch.linspace(t_start, 0.0, steps + 1, device=device)
    iterator = range(steps)
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(iterator, desc=f"fm-sdedit-{solver}", leave=False)
        except Exception:
            pass

    was_training = model.training
    model.eval()
    for i in iterator:
        t0 = float(times[i].item())
        t1 = float(times[i + 1].item())
        dt = t1 - t0
        v0 = model(x, time_tensor(t0, x.shape[0], device, t_scale))
        if solver == "euler":
            x = x + dt * v0
        else:
            x_pred = x + dt * v0
            v1 = model(x_pred, time_tensor(t1, x.shape[0], device, t_scale))
            x = x + 0.5 * dt * (v0 + v1)
    if was_training:
        model.train()
    if clamp:
        x = x.clamp(-1.0, 1.0)
        x_noised = x_noised.clamp(-1.0, 1.0)
    return x, x_noised


def velocity_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred.float(), target.float())


def tensor_stats(x: torch.Tensor) -> dict[str, float]:
    xf = x.detach().float()
    return {
        "mean": float(xf.mean()),
        "std": float(xf.std()),
        "min": float(xf.min()),
        "max": float(xf.max()),
    }


def autocast_ctx(device: torch.device, dtype: torch.dtype, enabled: bool):
    """Use the modern torch.amp API when available, otherwise fall back."""
    try:
        from torch.amp import autocast

        return autocast(device_type=device.type, dtype=dtype, enabled=enabled)
    except Exception:
        if device.type != "cuda":
            return nullcontext()
        from torch.cuda.amp import autocast as old_autocast

        return old_autocast(dtype=dtype, enabled=enabled)

