"""A compact DDPM-style U-Net.

The same backbone is used for the teacher (unconditional, ``cond_channels=0``)
and the student (conditioned on the NIR-I image via channel concatenation,
``cond_channels=1``).  Reusing one network definition keeps the two models in a
shared hypothesis space, which makes distillation well-behaved.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _resblock_fn(layer, h, temb):
    return layer(h, temb)


def _resblock_cat_fn(layer, h, skip, temb):
    return layer(torch.cat([h, skip], dim=1), temb)


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(half, 1)
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def group_norm(channels: int, num_groups: int) -> nn.GroupNorm:
    groups = math.gcd(int(num_groups), int(channels))
    if groups == 0:
        groups = 1
    return nn.GroupNorm(groups, channels)


class ResBlock(nn.Module):
    """Residual block with additive timestep conditioning."""

    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, dropout: float = 0.0, num_groups: int = 32):
        super().__init__()
        self.norm1 = group_norm(in_ch, num_groups)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_ch))
        self.norm2 = group_norm(out_ch, num_groups)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(temb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Multi-head self-attention over spatial positions."""

    def __init__(self, channels: int, num_groups: int = 32, num_heads: int = 4):
        super().__init__()
        if channels % num_heads != 0:
            num_heads = 1
        self.num_heads = num_heads
        self.norm = group_norm(channels, num_groups)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        head_dim = c // self.num_heads
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, head_dim, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = q.transpose(-1, -2).contiguous()
        k = k.transpose(-1, -2).contiguous()
        v = v.transpose(-1, -2).contiguous()
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 4, 8),
        num_res_blocks: int = 2,
        attention_resolutions: Sequence[int] = (8,),
        dropout: float = 0.0,
        num_groups: int = 32,
        time_embed_dim: int = 256,
        cond_channels: int = 0,
        grad_checkpoint: bool = False,
        use_time: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.cond_channels = cond_channels
        self.out_channels = out_channels
        self.time_embed_dim = time_embed_dim
        self.grad_checkpoint = grad_checkpoint
        self.use_time = use_time
        attention_resolutions = set(attention_resolutions)

        self.time_embed = nn.Sequential(
            nn.Linear(base_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        self.in_conv = nn.Conv2d(in_channels + cond_channels, base_channels, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        skip_channels = [base_channels]   # output of in_conv (first skip)
        ch = base_channels
        ds = 1
        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                block = nn.ModuleList([ResBlock(ch, out_ch, time_embed_dim, dropout, num_groups)])
                ch = out_ch
                if ds in attention_resolutions:
                    block.append(AttentionBlock(ch, num_groups))
                self.down_blocks.append(block)
                skip_channels.append(ch)
            if level != len(channel_mults) - 1:
                self.down_blocks.append(nn.ModuleList([Downsample(ch)]))
                skip_channels.append(ch)
                ds *= 2

        self.mid_block1 = ResBlock(ch, ch, time_embed_dim, dropout, num_groups)
        self.mid_attn = AttentionBlock(ch, num_groups)
        self.mid_block2 = ResBlock(ch, ch, time_embed_dim, dropout, num_groups)

        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            for i in range(num_res_blocks + 1):
                block = nn.ModuleList(
                    [ResBlock(ch + skip_channels.pop(), out_ch, time_embed_dim, dropout, num_groups)]
                )
                ch = out_ch
                if ds in attention_resolutions:
                    block.append(AttentionBlock(ch, num_groups))
                if level != 0 and i == num_res_blocks:
                    block.append(Upsample(ch))
                    ds //= 2
                self.up_blocks.append(block)

        self.out_norm = group_norm(ch, num_groups)
        self.out_conv = nn.Conv2d(ch, out_channels, 3, padding=1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, a=0.2)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor | None = None,
                cond: torch.Tensor | None = None) -> torch.Tensor:
        if self.cond_channels:
            if cond is None:
                raise ValueError("This UNet expects a conditioning tensor (cond).")
            x = torch.cat([x, cond], dim=1)

        if self.use_time:
            if t is None:
                raise ValueError("use_time=True requires a timestep tensor `t`.")
            temb = self.time_embed(timestep_embedding(t, self.time_embed[0].in_features))
        else:
            # deterministic (non-diffusion) mode: a single learned constant embedding
            temb = self.time_embed(timestep_embedding(
                torch.zeros(x.shape[0], device=x.device, dtype=torch.long),
                self.time_embed[0].in_features))
        use_ckpt = bool(self.grad_checkpoint) and self.training and torch.is_grad_enabled()
        h = self.in_conv(x)
        hs = [h]
        for block in self.down_blocks:
            for layer in block:
                if isinstance(layer, ResBlock):
                    h = checkpoint(_resblock_fn, layer, h, temb, use_reentrant=False) if use_ckpt else layer(h, temb)
                    hs.append(h)
                elif isinstance(layer, (AttentionBlock, Downsample)):
                    h = layer(h)
                    if isinstance(layer, Downsample):
                        hs.append(h)
                else:
                    raise TypeError(f"Unexpected layer: {type(layer)}")

        h = self.mid_block1(h, temb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, temb)

        for block in self.up_blocks:
            for layer in block:
                if isinstance(layer, ResBlock):
                    skip = hs.pop()
                    if use_ckpt:
                        h = checkpoint(_resblock_cat_fn, layer, h, skip, temb, use_reentrant=False)
                    else:
                        h = layer(torch.cat([h, skip], dim=1), temb)
                elif isinstance(layer, (AttentionBlock, Upsample)):
                    h = layer(h)
                else:
                    raise TypeError(f"Unexpected layer: {type(layer)}")

        if hs:
            raise RuntimeError("Skip-connection stack was not fully consumed; check architecture.")
        h = F.silu(self.out_norm(h))
        return self.out_conv(h)
