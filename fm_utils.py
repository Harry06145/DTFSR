"""Flow-matching student: teacher warm start, the six objectives and the rollout."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from flow_matching_teacher.fm_utils import flow_interpolant
from nir_translate.config import CycleConfig, TrainConfig
from nir_translate.losses import (
    bright_highfreq_stats_loss,
    cycle_loss,
    highfreq_stats_loss,
    histogram_loss,
    perivascular_contrast_loss,
)
from nir_translate.reverse import apply_reverse

from .adapter import ConditionalResidualStudent, build_conditional_student


def build_fm_student(cfg, device: torch.device, t_scale: float = 1000.0):
    """Build the frozen-teacher + gated residual adapter student."""
    if cfg.adapter.enabled:
        return build_conditional_student(cfg, device, t_scale=t_scale)
    raise ValueError("This release implements the adapter student (adapter.enabled=true).")


def load_teacher_state(path: str) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Load the EMA weights (falling back to the raw model) of a teacher checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("ema") if ckpt.get("ema") is not None else ckpt.get("model")
    if state is None:
        state = ckpt.get("state_dict")
    if state is None:
        raise KeyError(f"No EMA/model/state_dict found in teacher checkpoint: {path}")
    return state, ckpt


def initialize_student_from_teacher(
    student: nn.Module,
    teacher_state: Dict[str, torch.Tensor],
) -> None:
    """Load the frozen teacher weights into the student backbone."""
    if isinstance(student, ConditionalResidualStudent) or hasattr(student, "base"):
        initialize_student_from_teacher(student.base, teacher_state)
        return
    target = student.state_dict()
    missing = [k for k in teacher_state if k not in target]
    if missing:
        raise RuntimeError(f"Teacher/student state dict mismatch: missing={missing[:5]}")
    with torch.no_grad():
        for key, value in teacher_state.items():
            if key in target and target[key].shape == value.shape:
                target[key].copy_(value)


def flow_student_losses(
    student: nn.Module,
    a: torch.Tensor,
    b: torch.Tensor,
    cfg: TrainConfig,
    t_scale: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Conditional flow-matching loss ``L_cond`` (Eq. 17).

    Timesteps are drawn inside the range actually traversed by the inference
    rollout (``cond_t_min``/``cond_t_max``) so that the adapter is trained where
    it is used; the null branch stays exactly equal to the frozen teacher, so no
    distillation term is required.
    """
    n = b.shape[0]
    device = b.device

    cond = a
    if cfg.cond_dropout > 0:
        keep = (torch.rand(n, 1, 1, 1, device=device) >= cfg.cond_dropout).to(a.dtype)
        cond = a * keep

    t_min, t_max = float(cfg.cond_t_min), float(cfg.cond_t_max)
    if t_max < t_min:
        raise ValueError(f"cond_t_max < cond_t_min: {t_max} < {t_min}")
    t_cond = t_min + (t_max - t_min) * torch.rand(n, device=device, dtype=torch.float32)
    noise = torch.randn_like(b)
    x_t, target = flow_interpolant(b, noise, t_cond)
    v = student(x_t, t_cond * t_scale, cond=cond)
    l_cond = ((v - target) ** 2).mean()
    return cfg.w_cond * l_cond, {
        "loss_cond": l_cond.detach(),
        "t_cond_mean": t_cond.mean().detach(),
    }


def sdedit_flow_translate(
    student: nn.Module,
    x_init: torch.Tensor,
    t_start: float = 0.40,
    k_steps: int = 4,
    t_scale: float = 1000.0,
    guidance: float = 1.0,
    checkpoint_steps: bool = True,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Differentiable Flow-SDEdit rollout shared by training and inference.

    ``x_init`` is the NIR-IIa frame.  It is corrupted to ``t_start`` on the
    linear flow path and integrated back to ``t=0`` with deterministic Euler
    steps.  The frozen-backbone adapter applies its own gate inside ``forward``,
    so no second gate is applied here.
    """
    t_start = float(t_start)
    if not 0.0 <= t_start <= 1.0:
        raise ValueError(f"t_start must be in [0, 1], got {t_start}")
    k_steps = max(1, int(k_steps))
    if noise is None:
        noise = torch.randn_like(x_init)
    x = (1.0 - t_start) * x_init + t_start * noise

    def model_fn(xx: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
        v_cond = student(xx, tt * t_scale, cond=x_init)
        if guidance is not None and guidance != 1.0:
            v_null = student(xx, tt * t_scale, cond=torch.zeros_like(x_init))
            v_cond = v_null + guidance * (v_cond - v_null)
        return v_cond

    times = torch.linspace(t_start, 0.0, k_steps + 1, device=x_init.device)
    for i in range(k_steps):
        t0 = float(times[i].item())
        t1 = float(times[i + 1].item())

        def step(xx: torch.Tensor, ta: float = t0, tb: float = t1) -> torch.Tensor:
            tt = torch.full((xx.shape[0],), ta, device=xx.device, dtype=torch.float32)
            return xx + (tb - ta) * model_fn(xx, tt)

        use_ckpt = checkpoint_steps and torch.is_grad_enabled()
        x = checkpoint(step, x, use_reentrant=False) if use_ckpt else step(x)
    return x.clamp(-1.0, 1.0)


class StudentObjective:
    """The six terms of Eq. (22), evaluated on one differentiable rollout."""

    def __init__(self, cfg: TrainConfig, cycle_cfg: CycleConfig, t_scale: float = 1000.0) -> None:
        self.cfg = cfg
        self.cyc = cycle_cfg
        self.t_scale = float(t_scale)

    def translate(
        self,
        student: nn.Module,
        a: torch.Tensor,
        t_start: Optional[float] = None,
        k_steps: Optional[int] = None,
        checkpoint_steps: Optional[bool] = None,
        guidance: Optional[float] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        c = self.cyc
        return sdedit_flow_translate(
            student,
            a,
            t_start=c.t_start if t_start is None else t_start,
            k_steps=c.k_steps if k_steps is None else k_steps,
            t_scale=self.t_scale,
            guidance=self.cfg.uncond_guidance if guidance is None else guidance,
            checkpoint_steps=c.checkpoint_steps if checkpoint_steps is None else checkpoint_steps,
            noise=noise,
        )

    def losses(
        self,
        student: nn.Module,
        reverse: nn.Module,
        a: torch.Tensor,
        real_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Return ``(total, logs, b_hat)`` for the five non-conditional terms."""
        c = self.cyc
        b_hat = self.translate(student, a, guidance=1.0)
        a_rec = apply_reverse(reverse, b_hat, c.reverse_residual)

        l_cycle = cycle_loss(a_rec, a)
        l_hist = histogram_loss(b_hat, real_b) if c.w_hist > 0 else b_hat.new_zeros(())
        l_hf = highfreq_stats_loss(b_hat, real_b, c.hf_scale) if c.w_hf > 0 else b_hat.new_zeros(())
        l_bright = (
            bright_highfreq_stats_loss(
                b_hat, real_b, a,
                scale=c.bright_hf_scale,
                sigma=c.bright_hf_sigma,
                quantile=c.bright_hf_quantile,
            )
            if c.w_bright_hf > 0 else b_hat.new_zeros(())
        )
        l_vessel = (
            perivascular_contrast_loss(
                b_hat, a,
                scales=c.vessel_scales,
                quantile=c.vessel_quantile,
                annulus_radius=c.vessel_annulus_radius,
                target=c.vessel_contrast_target,
                eps=c.vessel_contrast_eps,
            )
            if c.w_vessel_contrast > 0 else b_hat.new_zeros(())
        )

        total = (
            c.w_cycle * l_cycle
            + c.w_hist * l_hist
            + c.w_hf * l_hf
            + c.w_bright_hf * l_bright
            + c.w_vessel_contrast * l_vessel
        )
        logs = {
            "loss_cycle": l_cycle.detach(),
            "loss_hist": l_hist.detach(),
            "loss_hf": l_hf.detach(),
            "loss_bright": l_bright.detach(),
            "loss_vessel": l_vessel.detach(),
            "b_hat_mean": b_hat.detach().mean(),
            "b_hat_std": b_hat.detach().std(),
        }
        return total, logs, b_hat.detach()
