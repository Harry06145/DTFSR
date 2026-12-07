"""Lightweight dataclass-based configuration with YAML loading and CLI overrides."""
from __future__ import annotations

import dataclasses
import os
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, List, Optional, Tuple, Union

import yaml


def _to_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_to_tuple(v) for v in value)
    return value


def _strip_optional(ftype):
    """``Optional[X]`` -> ``X`` (annotations are strings under PEP 563)."""
    if typing.get_origin(ftype) is typing.Union:
        non_none = [a for a in typing.get_args(ftype) if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return ftype


def _build(cls: type, data: dict):
    """Recursively build a (possibly nested) dataclass from a plain dict."""
    if not is_dataclass(cls):
        return data
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        raw = data[f.name]
        ftype = _strip_optional(hints.get(f.name, f.type))
        if is_dataclass(ftype) and isinstance(raw, dict):
            kwargs[f.name] = _build(ftype, raw)
        elif typing.get_origin(ftype) in (tuple, list) and isinstance(raw, list):
            kwargs[f.name] = tuple(raw) if typing.get_origin(ftype) is tuple else list(raw)
        else:
            kwargs[f.name] = raw
    return cls(**kwargs)


@dataclass
class DataConfig:
    root: str = "data/NIR-II-unpaired"
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"
    domain_a: str = "A"          # NIR-I  (source window)
    domain_b: str = "B"          # NIR-II (target window)
    ext: str = ".png"
    # Target spatial resolution fed to the diffusion models. int -> square.
    image_size: Any = 256
    # One of: 'none' (keep the native resolution), 'resize' (stretch to square),
    #         'crop' (short-side resize + center crop), 'pad' (long-side resize + pad).
    resize_mode: str = "resize"
    # Super-resolution conditioning: downsample domain A by this factor and
    # upsample it back to the network resolution.  ``2`` turns the student
    # into a 2x SR model (e.g. 320x256 input -> 640x512 output) while the
    # target frame B is never degraded.  ``1`` disables the transform.
    sr_factor: int = 1
    augment: bool = True         # random hflip/vflip during training
    paired: bool = False         # read matched filenames when available (semi-paired eval)
    channels: int = 1            # 1 = grayscale (NIR images), 3 = RGB
    limit: Optional[int] = None  # cap the number of samples (debug/smoke runs)
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class UNetConfig:
    in_channels: int = 1
    out_channels: int = 1
    base_channels: int = 64
    channel_mults: Tuple[int, ...] = (1, 2, 4, 8)
    num_res_blocks: int = 2
    attention_resolutions: Tuple[int, ...] = (8,)  # downsampling factors w/ self-attention
    dropout: float = 0.0
    num_groups: int = 32
    time_embed_dim: int = 256
    grad_checkpoint: bool = False  # trade compute for memory at high resolution
    cond_mode: str = "concat"    # 'concat' (extra input channels) | 'none'
    cond_channels: int = 0       # number of conditioning channels appended to the input


@dataclass
class AdapterConfig:
    """Frozen-backbone conditional residual adapter (FM student).

    The base student is initialised from the teacher and kept frozen.  The
    adapter predicts a velocity residual ``dv(x, t | A)`` and the effective
    velocity is ``v_teacher + g(t) * dv``.  ``g(t)`` is zero below
    ``gate_t_min`` and one above ``gate_t_max`` so the low-t teacher tail is
    preserved exactly.  The final adapter convolution is zero-initialised, so
    the whole student starts as an exact copy of the teacher.
    """

    enabled: bool = False
    base_channels: int = 32
    channel_mults: Tuple[int, ...] = (1, 2, 4)
    num_res_blocks: int = 1
    attention_resolutions: Tuple[int, ...] = ()
    dropout: float = 0.0
    num_groups: int = 32
    time_embed_dim: int = 128
    grad_checkpoint: bool = True
    gate_t_min: float = 0.20
    gate_t_max: float = 0.30
    # Adapter conditioning.  ``raw`` keeps the original behaviour (the adapter
    # sees ``x_t`` plus the raw NIR-I condition).  ``tophat`` additionally
    # concatenates a multi-scale white top-hat bank (thin vessels / scattering
    # halo) and a low-pass background channel, turning the A -> B problem into
    # vessel enhancement + background denoising.
    cond_mode: str = "raw"          # 'raw' | 'tophat'
    tophat_scales: Tuple[int, ...] = (7, 12, 20)
    tophat_low_sigma: float = 15.0
    tophat_gain: float = 1.0
    tophat_include_low: bool = True


@dataclass
class TrainConfig:
    output_dir: str = "runs"
    exp_name: str = "teacher_b"
    seed: int = 1234
    batch_size: int = 8
    accum_steps: int = 1         # gradient accumulation (effective batch = batch_size * accum_steps)
    lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    epochs: int = 200
    max_steps: Optional[int] = None  # stop after N optimizer steps (takes over as the bound)
    save_every: int = 5
    val_every: int = 5
    num_val_samples: int = 4
    amp: bool = True             # mixed precision on CUDA
    amp_dtype: str = "fp16"      # 'fp16' (GradScaler) | 'bf16' (no scaler, no overflow)
    device: str = "auto"         # 'auto' | 'cuda' | 'cpu'
    log_every: int = 50
    resume: Optional[str] = None
    teacher_ckpt: Optional[str] = None   # path to the trained teacher checkpoint
    loss_weight: str = "uniform" # 'uniform' | 'snr' | 'min_snr' eps-loss weighting
    cond_dropout: float = 0.1    # drop the A condition with this prob (enables CFG)
    # --- student-only distillation weights ---
    w_cond: float = 1.0          # conditional denoising loss (A -> B)
    w_distill: float = 1.0       # score/epsilon distillation KL(stu || tea)
    w_prior: float = 0.5         # teacher-prior (ELBO) KL on the translated output
    w_cycle: float = 0.0         # optional cycle/structure consistency
    distill_t_min: float = 0.0   # restrict distillation to t/T in [t_min, t_max]
    distill_t_max: float = 1.0
    cond_t_min: float = 0.0      # restrict the conditional FM loss to the timesteps
    cond_t_max: float = 1.0      # actually visited by the inference rollout
    distill_mode: str = "legacy" # 'legacy' (conditional eps vs teacher) | 'uncond' (marginal KL)
    uncond_guidance: float = 1.0 # classifier-free guidance scale at sampling
    # --- partial fine-tuning / teacher anchoring ---
    freeze_backbone: bool = False        # freeze every student parameter not matched below
    trainable_prefixes: Tuple[str, ...] = ()  # exact names or module prefixes, e.g. ('in_conv.weight',)
    freeze_in_conv_shared: bool = True   # keep the shared (non-conditioning) input columns at teacher


@dataclass
class CycleConfig:
    """The five non-conditional terms of Eq. (22) and the reverse generator.

    ``L_cycle`` maps the translated frame back to the input window through the
    residual generator ``G_BA``; ``L_hist``, ``L_hf`` and ``L_bright`` match the
    NIR-IIb intensity law, its global high-pass moment and its signal-conditioned
    high-pass moment respectively; ``L_vessel`` enforces perivascular contrast
    inside the vessel support of the input frame.  All constraints are
    alignment-free, as required by unpaired cross-window data.
    """

    enabled: bool = True
    # --- differentiable SDEdit rollout -------------------------------------
    t_start: float = 0.40
    k_steps: int = 4
    # Inference-only overrides (training always uses t_start / k_steps).
    inference_t_start: Optional[float] = None
    inference_k_steps: Optional[int] = None
    checkpoint_steps: bool = True
    # --- L_hist / L_hf ------------------------------------------------------
    w_hist: float = 0.2
    w_hf: float = 0.5
    hf_scale: int = 5
    # --- L_bright -----------------------------------------------------------
    w_bright_hf: float = 0.5
    bright_hf_scale: int = 5
    bright_hf_sigma: float = 8.0
    bright_hf_quantile: float = 0.98
    # --- L_vessel -----------------------------------------------------------
    w_vessel_contrast: float = 0.2
    vessel_scales: Tuple[int, ...] = (7, 12, 20)
    vessel_quantile: float = 0.998
    vessel_annulus_radius: int = 6
    vessel_contrast_target: float = 0.78
    vessel_contrast_eps: float = 0.15
    # --- L_cycle (reverse generator G_BA) -----------------------------------
    w_cycle: float = 0.5
    reverse_base_channels: int = 32
    reverse_channel_mults: Tuple[int, ...] = (1, 2, 4)
    reverse_num_res_blocks: int = 1
    reverse_attention_resolutions: Tuple[int, ...] = ()
    reverse_dropout: float = 0.0
    reverse_grad_checkpoint: bool = True
    reverse_residual: bool = True   # a_rec = clamp(b_hat + tanh(out), -1, 1)
    reverse_lr: float = 1e-4


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    unet: UNetConfig = field(default_factory=UNetConfig)
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    cycle: CycleConfig = field(default_factory=CycleConfig)


def _apply_overrides(data: dict, overrides: List[str]) -> dict:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item!r}")
        key, value = item.split("=", 1)
        value = yaml.safe_load(value)
        node = data
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return data


def load_config(path: Optional[str] = None, overrides: Optional[List[str]] = None) -> Config:
    data: dict = {}
    if path is not None:
        with open(path, "r") as fh:
            data = yaml.safe_load(fh) or {}
    if overrides:
        data = _apply_overrides(data, overrides)
    cfg = _build(Config, data)
    cfg.data.image_size = _normalise_size(cfg.data.image_size)
    return cfg


def _normalise_size(size: Any) -> Tuple[int, int]:
    if isinstance(size, int):
        return (size, size)
    if isinstance(size, (list, tuple)) and len(size) == 2:
        return (int(size[0]), int(size[1]))
    raise ValueError(f"Unsupported image_size: {size!r}")


def config_to_dict(cfg: Config) -> dict:
    def _enc(obj):
        if dataclasses.is_dataclass(obj):
            return {f.name: _enc(getattr(obj, f.name)) for f in fields(obj)}
        if isinstance(obj, tuple):
            return list(obj)
        return obj

    return _enc(cfg)
