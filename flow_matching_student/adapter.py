"""Frozen-backbone conditional residual adapter for the FM student.

The adapter adds a multi-scale velocity residual on top of the frozen teacher
copy:

    v(x, t | A) = v_teacher(x, t) + g(t) * mask(A) * dv(x, t | A)

``dv`` is a small multi-scale U-Net whose output convolution is
zero-initialised, so ``v == v_teacher`` at initialisation.  ``g(t)`` is a
smooth gate that is exactly zero for ``t / t_scale <= gate_t_min`` and exactly
one for ``t / t_scale >= gate_t_max``.  ``mask(A)`` is zero for the null
condition, which makes the null branch *exactly* the frozen teacher even after
the adapter has been trained.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from nir_translate.config import Config
from nir_translate.models.unet import UNet
from nir_translate.tophat import tophat_condition, tophat_feature_channels


class ConditionalResidualStudent(nn.Module):
    """Frozen UNet teacher copy plus a trainable conditional residual U-Net."""

    def __init__(
        self,
        base: UNet,
        adapter: UNet,
        gate_t_min: float = 0.20,
        gate_t_max: float = 0.30,
        t_scale: float = 1000.0,
        cond_mode: str = "raw",
        tophat_scales=(7, 12, 20),
        tophat_low_sigma: float = 15.0,
        tophat_gain: float = 1.0,
        tophat_include_low: bool = True,
    ) -> None:
        super().__init__()
        self.base = base
        self.adapter = adapter
        self.cond_gate_t_min = float(gate_t_min)
        self.cond_gate_t_max = float(gate_t_max)
        self.t_scale = float(t_scale)
        self.has_internal_gate = self.cond_gate_t_max > self.cond_gate_t_min
        if cond_mode not in ("raw", "tophat"):
            raise ValueError(f"Unknown adapter cond_mode: {cond_mode!r}")
        self.cond_mode = cond_mode
        self.tophat_scales = tuple(int(s) for s in tophat_scales)
        self.tophat_low_sigma = float(tophat_low_sigma)
        self.tophat_gain = float(tophat_gain)
        self.tophat_include_low = bool(tophat_include_low)
        self.freeze_base()

    def freeze_base(self) -> None:
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()

    def train(self, mode: bool = True) -> "ConditionalResidualStudent":
        super().train(mode)
        # The backbone is frozen; keeping it in eval also disables its gradient
        # checkpointing and keeps GroupNorm/dropout behaviour fixed.
        self.base.eval()
        return self

    def eval(self) -> "ConditionalResidualStudent":
        super().eval()
        self.base.eval()
        return self

    def _gate(self, t: torch.Tensor, batch: int) -> torch.Tensor:
        if not self.has_internal_gate:
            return torch.ones(batch, device=t.device, dtype=torch.float32)
        t_frac = (t.float() / self.t_scale).clamp(0.0, 1.0)
        gate = (
            (t_frac - self.cond_gate_t_min)
            / max(self.cond_gate_t_max - self.cond_gate_t_min, 1e-8)
        ).clamp(0.0, 1.0)
        return gate * gate * (3.0 - 2.0 * gate)

    def null_velocity(self, x: torch.Tensor, t: Optional[torch.Tensor]) -> torch.Tensor:
        """Velocity of the frozen teacher/null branch (no grad, no adapter)."""
        if t is None:
            raise ValueError("ConditionalResidualStudent requires a timestep tensor")
        with torch.no_grad():
            return self.base(x, t, cond=torch.zeros_like(x))

    def forward(
        self,
        x: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if t is None:
            raise ValueError("ConditionalResidualStudent requires a timestep tensor")
        if cond is None:
            return self.null_velocity(x, t)

        v_null = self.null_velocity(x, t)
        if self.cond_mode == "tophat":
            feats = tophat_condition(
                cond,
                scales=self.tophat_scales,
                low_sigma=self.tophat_low_sigma,
                include_low=self.tophat_include_low,
                gain=self.tophat_gain,
            )
            adapter_input = torch.cat([x, feats.to(dtype=x.dtype)], dim=1)
        else:
            adapter_input = x
        delta = self.adapter(adapter_input, t, cond=cond)

        gate = self._gate(t, x.shape[0]).to(dtype=delta.dtype)[:, None, None, None]
        # Explicitly zero the residual for an all-zero (dropped/null) condition.
        # The adapter forward is still executed so every trainable parameter is
        # part of the DDP graph even when a whole batch is condition-dropped.
        cond_mask = (cond.detach().abs().flatten(1).amax(dim=1) > 0)
        mask = cond_mask.to(dtype=delta.dtype)[:, None, None, None]
        return v_null + gate * mask * delta


def build_conditional_student(cfg: Config, device: torch.device,
                              t_scale: float = 1000.0) -> ConditionalResidualStudent:
    """Build a frozen teacher copy plus a trainable multi-scale adapter."""
    from nir_translate.common import build_student

    base = build_student(cfg, device)
    a = cfg.adapter
    cond_mode = str(getattr(a, "cond_mode", "raw"))
    extra = tophat_feature_channels(
        getattr(a, "tophat_scales", (7, 12, 20)),
        getattr(a, "tophat_include_low", True),
        enabled=(cond_mode == "tophat"),
    )
    adapter = UNet(
        in_channels=cfg.unet.in_channels + extra,
        out_channels=cfg.unet.out_channels,
        base_channels=a.base_channels,
        channel_mults=tuple(a.channel_mults),
        num_res_blocks=a.num_res_blocks,
        attention_resolutions=tuple(a.attention_resolutions),
        dropout=a.dropout,
        num_groups=a.num_groups,
        time_embed_dim=a.time_embed_dim,
        cond_channels=cfg.data.channels,
        grad_checkpoint=a.grad_checkpoint,
    ).to(device)
    # UNet already zero-initialises out_conv; make the intent explicit here so
    # the adapter contract does not depend on an unrelated implementation detail.
    with torch.no_grad():
        adapter.out_conv.weight.zero_()
        if adapter.out_conv.bias is not None:
            adapter.out_conv.bias.zero_()
    return ConditionalResidualStudent(
        base, adapter, gate_t_min=a.gate_t_min, gate_t_max=a.gate_t_max, t_scale=t_scale,
        cond_mode=cond_mode,
        tophat_scales=getattr(a, "tophat_scales", (7, 12, 20)),
        tophat_low_sigma=getattr(a, "tophat_low_sigma", 15.0),
        tophat_gain=getattr(a, "tophat_gain", 1.0),
        tophat_include_low=getattr(a, "tophat_include_low", True),
    )


def initialize_conditional_student_from_teacher(
    student: ConditionalResidualStudent,
    teacher_state: dict,
) -> None:
    from .fm_utils import initialize_student_from_teacher

    initialize_student_from_teacher(student.base, teacher_state)
