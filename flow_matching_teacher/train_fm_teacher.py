"""Train an unconditional flow-matching teacher on the NIR-II (B) domain.

    torchrun --standalone --nproc_per_node=8 \
        -m flow_matching_teacher.train_fm_teacher \
        --config flow_matching_teacher/config.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import nullcontext
from typing import Optional

import torch
import yaml
from torch.utils.data import DataLoader, DistributedSampler

from nir_translate.common import (
    amp_dtype_from_name,
    build_teacher,
    ema_scope,
    make_autocast,
    make_grad_scaler,
    needs_grad_scaler,
)
from nir_translate.config import config_to_dict, load_config
from nir_translate.data import build_dataset
from nir_translate.distributed import (
    barrier,
    cleanup,
    get_rank,
    get_world_size,
    init_distributed,
    is_main_process,
    setup_device,
    wrap_ddp,
)
from nir_translate.utils import (
    AverageMeter,
    CSVLogger,
    EMAModel,
    ensure_dir,
    save_tensor_images,
    set_seed,
)

from flow_matching_teacher.fm_utils import flow_interpolant, sample_flow, tensor_stats, velocity_mse


def _save_checkpoint(path: str, model, ema: EMAModel, optimizer, step: int, cfg, fm_cfg: dict) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.shadow,
            "optimizer": optimizer.state_dict(),
            "step": step,
            "config": config_to_dict(cfg),
            "fm": dict(fm_cfg),
        },
        path,
    )


def _monitor_sample(
    model,
    ema: EMAModel,
    shape: tuple[int, ...],
    device: torch.device,
    out_dir: str,
    step: int,
    fm_cfg: dict,
) -> None:
    with ema_scope(ema, model):
        imgs = sample_flow(
            model,
            shape,
            steps=int(fm_cfg.get("monitor_steps", 25)),
            solver=str(fm_cfg.get("solver", "heun")),
            device=device,
            t_scale=float(fm_cfg.get("t_scale", 1000.0)),
            seed=int(fm_cfg.get("seed", 0)) + step,
        )
    path = os.path.join(out_dir, "samples", f"step_{step:06d}.png")
    save_tensor_images(imgs, path, nrow=min(4, imgs.shape[0]))
    stats = tensor_stats(imgs)
    with open(os.path.join(out_dir, "samples", "stats.jsonl"), "a") as fh:
        fh.write(json.dumps({"step": step, **stats}) + "\n")
    print(f"[fm] sample step {step}: {stats} -> {path}", flush=True)


def train(args) -> str:
    with open(args.config, "r") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = load_config(args.config, args.overrides)
    fm_cfg = dict(raw.get("fm", {}))
    fm_cfg.update({k: getattr(args, k) for k in ("solver", "t_scale", "sample_every") if getattr(args, k) is not None})

    ddp = init_distributed()
    device = setup_device(cfg.train.device)
    rank, world_size = get_rank(), get_world_size()
    main = is_main_process()
    set_seed(cfg.train.seed + rank)

    out_dir = ensure_dir(os.path.join(cfg.train.output_dir, cfg.train.exp_name))
    ckpt_dir = ensure_dir(os.path.join(out_dir, "checkpoints"))
    ensure_dir(os.path.join(out_dir, "samples"))
    if main:
        with open(os.path.join(out_dir, "config.json"), "w") as fh:
            json.dump(config_to_dict(cfg), fh, indent=2)
        with open(os.path.join(out_dir, "fm_config.json"), "w") as fh:
            json.dump(fm_cfg, fh, indent=2)

    dataset = build_dataset(
        cfg.data,
        cfg.data.train_split,
        domains=("b",),
        augment=cfg.data.augment,
        limit=cfg.data.limit,
    )
    sampler = None
    if ddp:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=True,
        persistent_workers=cfg.data.num_workers > 0,
    )

    model = build_teacher(cfg, device)
    ema = EMAModel(model, cfg.train.ema_decay)
    model_ddp = wrap_ddp(model, device) if ddp else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    amp_dtype = amp_dtype_from_name(cfg.train.amp_dtype)
    use_amp = bool(cfg.train.amp) and device.type == "cuda"
    autocast = make_autocast(use_amp, amp_dtype, device.type)
    scaler = make_grad_scaler(use_amp and needs_grad_scaler(amp_dtype))

    start_step = 0
    if cfg.train.resume:
        ckpt = torch.load(cfg.train.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if ckpt.get("ema"):
            ema.shadow = {k: v.to(device) for k, v in ckpt["ema"].items()}
        if ckpt.get("optimizer"):
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        if main:
            print(f"[fm] resumed {cfg.train.resume} at step {start_step}", flush=True)

    max_steps = int(cfg.train.max_steps or (cfg.train.epochs * max(1, len(loader))))
    accum = max(1, int(cfg.train.accum_steps))
    t_scale = float(fm_cfg.get("t_scale", 1000.0))
    sample_every = int(fm_cfg.get("sample_every", 0) or 0)
    monitor_count = int(fm_cfg.get("monitor_samples", 4))
    sample_shape = (monitor_count, cfg.data.channels, *tuple(cfg.data.image_size))

    logger = CSVLogger(
        os.path.join(out_dir, "log.csv"),
        ["step", "loss", "lr", "elapsed_s"],
    ) if main else None
    meter = AverageMeter()
    global_step = start_step
    epoch = start_step // max(1, len(loader))
    micro = 0
    t0 = time.time()
    if main:
        print(
            f"[fm] teacher={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M"
            f" | device={device} | world_size={world_size}"
            f" | steps={max_steps} | batch={cfg.train.batch_size} | accum={accum}"
            f" | effective_batch={cfg.train.batch_size * accum * world_size}"
            f" | t_scale={t_scale}",
            flush=True,
        )

    def optimizer_step() -> None:
        nonlocal global_step, micro
        if cfg.train.grad_clip:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        ema.update(model)
        global_step += 1
        micro = 0

        if main and global_step % cfg.train.log_every == 0:
            row = {
                "step": global_step,
                "loss": meter.avg,
                "lr": optimizer.param_groups[0]["lr"],
                "elapsed_s": round(time.time() - t0, 1),
            }
            logger.log(row)
            print(f"[fm] step {global_step:6d} | loss {meter.avg:.6e} | {time.time() - t0:.0f}s", flush=True)
            meter.reset()

        if global_step % cfg.train.save_every == 0:
            if main:
                _save_checkpoint(
                    os.path.join(ckpt_dir, f"fm_teacher_step{global_step:06d}.pt"),
                    model,
                    ema,
                    optimizer,
                    global_step,
                    cfg,
                    fm_cfg,
                )

        if sample_every and global_step % sample_every == 0:
            barrier()
            if main:
                _monitor_sample(model, ema, sample_shape, device, out_dir, global_step, fm_cfg)
            barrier()

    model.train()
    while global_step < max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            b = batch["b"].to(device, non_blocking=True)
            t = torch.rand(b.shape[0], device=device)
            noise = torch.randn_like(b)
            x_t, target = flow_interpolant(b, noise, t)
            with autocast():
                pred = model_ddp(x_t, t * t_scale)
                loss = velocity_mse(pred, target)
            scaler.scale(loss / accum).backward()
            meter.update(loss.item(), b.shape[0])
            micro += 1
            if micro % accum == 0:
                optimizer_step()
                if global_step >= max_steps:
                    break
            if global_step >= max_steps:
                break
        if micro % accum:
            optimizer_step()
        epoch += 1

    barrier()
    if main:
        _save_checkpoint(
            os.path.join(ckpt_dir, "fm_teacher_last.pt"),
            model,
            ema,
            optimizer,
            global_step,
            cfg,
            fm_cfg,
        )
        # Avoid duplicating the periodic sample when training ends exactly on it.
        if not (sample_every and global_step % sample_every == 0):
            _monitor_sample(model, ema, sample_shape, device, out_dir, global_step, fm_cfg)
        if logger is not None:
            logger.close()
    barrier()
    cleanup()
    return os.path.join(ckpt_dir, "fm_teacher_last.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an unconditional flow-matching NIR-II teacher.")
    parser.add_argument("--config", default="flow_matching_teacher/config.yaml")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[])
    parser.add_argument("--solver", default=None, choices=["euler", "heun"])
    parser.add_argument("--t-scale", type=float, default=None)
    parser.add_argument("--sample-every", type=int, default=None)
    args = parser.parse_args()
    ckpt = train(args)
    if is_main_process():
        print(f"[fm] checkpoint -> {ckpt}")


if __name__ == "__main__":
    main()

