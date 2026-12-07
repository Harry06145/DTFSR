"""Train the DTFSR adapter student on unpaired cross-window data.

The frozen flow-matching teacher models the NIR-IIb distribution; a compact
gated residual adapter (about 2.5 M parameters) predicts the velocity residual
between the two windows and is supervised by the six terms of Eq. (22):

    L = w_cond L_cond + w_cycle L_cycle + w_hist L_hist
      + w_hf L_hf + w_bright L_bright + w_vessel L_vessel.

Usage
-----
    python -m flow_matching_student.train_student --config configs/student_wfi_2x.yaml

Multi-GPU training uses ``torchrun --nproc_per_node=N``; the script detects the
distributed environment automatically.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from flow_matching_student.fm_utils import (
    StudentObjective,
    build_fm_student,
    flow_student_losses,
    initialize_student_from_teacher,
    load_teacher_state,
    sdedit_flow_translate,
)
from nir_translate.common import (
    amp_dtype_from_name,
    build_reverse_generator,
    build_teacher,
    describe_model,
    ema_scope,
    load_checkpoint,
    make_autocast,
    make_grad_scaler,
    needs_grad_scaler,
    save_checkpoint,
)
from nir_translate.config import Config, config_to_dict, load_config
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

LOG_FIELDS = [
    "step", "epoch", "loss", "loss_cond", "loss_cycle", "loss_hist", "loss_hf",
    "loss_bright", "loss_vessel", "b_hat_mean", "b_hat_std", "lr", "sec",
]


def _extra(global_step: int, teacher_ckpt: str, teacher_step: int, flow_cfg: dict,
           reverse=None, opt_reverse=None) -> dict:
    extra = {
        "global_step": global_step,
        "teacher_ckpt": teacher_ckpt,
        "teacher_step": teacher_step,
        "flow": dict(flow_cfg),
    }
    if reverse is not None:
        extra["reverse"] = reverse.state_dict()
    if opt_reverse is not None:
        extra["opt_reverse"] = opt_reverse.state_dict()
    return extra


def _save(ckpt_dir: str, student, ema, opt_student, epoch: int, global_step: int,
          cfg: Config, teacher_ckpt: str, teacher_step: int, flow_cfg: dict,
          reverse=None, opt_reverse=None) -> str:
    step_path = os.path.join(ckpt_dir, f"fm_student_step{global_step:06d}.pt")
    last_path = os.path.join(ckpt_dir, "fm_student_last.pt")
    tmp = step_path + ".tmp"
    save_checkpoint(tmp, student, ema, opt_student, epoch, cfg,
                    extra=_extra(global_step, teacher_ckpt, teacher_step, flow_cfg,
                                 reverse, opt_reverse))
    os.replace(tmp, step_path)
    link_tmp = last_path + f".tmp.{os.getpid()}"
    if os.path.exists(link_tmp):
        os.unlink(link_tmp)
    os.link(step_path, link_tmp)
    os.replace(link_tmp, last_path)
    return step_path


def _preview(student, ema, batch: dict, device, out_dir: str, step: int, cfg: Config,
             t_scale: float, autocast) -> None:
    a = batch["a"].to(device)
    c = cfg.cycle
    t_start = c.inference_t_start if c.inference_t_start is not None else c.t_start
    k_steps = c.inference_k_steps if c.inference_k_steps is not None else c.k_steps
    with torch.no_grad(), ema_scope(ema, student), autocast():
        b_hat = sdedit_flow_translate(
            student, a, t_start=t_start, k_steps=k_steps, t_scale=t_scale,
            guidance=cfg.train.uncond_guidance, checkpoint_steps=False,
        )
    save_tensor_images(b_hat.float(), os.path.join(out_dir, "samples", f"step{step:06d}.png"),
                       nrow=min(4, b_hat.shape[0]))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", nargs="*", default=[],
                        help="dotted overrides, e.g. train.lr=1e-4 train.max_steps=100")
    return parser.parse_args()


def train(args) -> str:
    with open(args.config, "r") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = load_config(args.config, args.overrides)
    flow_cfg = dict(raw.get("flow", {}))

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
        with open(os.path.join(out_dir, "flow_config.json"), "w") as fh:
            json.dump(flow_cfg, fh, indent=2)

    # ---- data -------------------------------------------------------------
    train_ds = build_dataset(cfg.data, cfg.data.train_split,
                             augment=cfg.data.augment, limit=cfg.data.limit)
    sampler = None
    if ddp:
        sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank,
                                     shuffle=True, drop_last=True)
    loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=True,
        persistent_workers=cfg.data.num_workers > 0,
    )
    val_ds = build_dataset(cfg.data, cfg.data.val_split, augment=False,
                           limit=cfg.train.num_val_samples)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.num_val_samples, shuffle=False,
                            num_workers=0, drop_last=False)
    val_batch = next(iter(val_loader))

    # ---- models -----------------------------------------------------------
    teacher_ckpt = str(cfg.train.teacher_ckpt or "")
    if not teacher_ckpt:
        raise ValueError("train.teacher_ckpt must point to a trained flow-matching teacher")
    teacher_state, teacher_meta = load_teacher_state(teacher_ckpt)
    teacher_step = int(teacher_meta.get("global_step", teacher_meta.get("step", -1)))
    expected = flow_cfg.get("expected_teacher_step")
    if expected is not None and teacher_step >= 0 and int(expected) != teacher_step and main:
        print(f"[fm] warning: teacher step {teacher_step} != expected {expected}", flush=True)

    teacher = build_teacher(cfg, device).eval()
    teacher.load_state_dict({k: v.to(device) for k, v in teacher_state.items()})
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = build_fm_student(cfg, device).to(device)
    initialize_student_from_teacher(student, teacher_state)
    reverse = build_reverse_generator(cfg, device).to(device)
    if main:
        print(describe_model("student (adapter trainable)", student), flush=True)
        print(describe_model("reverse G_BA", reverse), flush=True)

    student_ddp = wrap_ddp(student, device) if ddp else student
    reverse_ddp = wrap_ddp(reverse, device) if ddp else reverse

    ema = EMAModel(student, cfg.train.ema_decay)
    opt_student = AdamW([p for p in student.parameters() if p.requires_grad],
                        lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    opt_reverse = AdamW(reverse.parameters(), lr=cfg.cycle.reverse_lr,
                        weight_decay=0.0)

    amp_dtype = amp_dtype_from_name(cfg.train.amp_dtype)
    use_amp = bool(cfg.train.amp) and device.type == "cuda"
    autocast = make_autocast(use_amp, amp_dtype, device.type)
    scaler = make_grad_scaler(use_amp and needs_grad_scaler(amp_dtype))

    start_step = 0
    if cfg.train.resume:
        ckpt = load_checkpoint(cfg.train.resume, device, use_ema=False)
        student.load_state_dict(ckpt["model"])
        if ckpt.get("ema"):
            ema.shadow = {k: v.to(device) for k, v in ckpt["ema"].items()}
        if ckpt.get("optimizer"):
            opt_student.load_state_dict(ckpt["optimizer"])
        if ckpt.get("reverse"):
            reverse.load_state_dict(ckpt["reverse"])
        if ckpt.get("opt_reverse"):
            opt_reverse.load_state_dict(ckpt["opt_reverse"])
        start_step = int(ckpt.get("global_step", ckpt.get("step", 0)))
        if main:
            print(f"[fm] resumed {cfg.train.resume} at step {start_step}", flush=True)

    objective = StudentObjective(cfg.train, cfg.cycle, t_scale=float(flow_cfg.get("t_scale", 1000.0)))
    t_scale = float(flow_cfg.get("t_scale", 1000.0))

    max_steps = int(cfg.train.max_steps or (cfg.train.epochs * max(1, len(loader))))
    accum = max(1, int(cfg.train.accum_steps))
    logger = CSVLogger(os.path.join(out_dir, "log.csv"), LOG_FIELDS) if main else None

    meters = {k: AverageMeter() for k in ["loss", "cond", "cycle", "hist", "hf", "bright", "vessel"]}
    step = start_step
    started = time.time()
    student_ddp.train()
    reverse_ddp.train()
    progress = tqdm(total=max_steps, initial=start_step, disable=not main, ncols=110)
    batches = iter(loader)

    while step < max_steps:
        batch = next(batches, None)
        if batch is None:
            if sampler is not None:
                sampler.set_epoch(step)
            batches = iter(loader)
            batch = next(batches)
        step += 1
        a = batch["a"].to(device, non_blocking=True)
        b = batch["b"].to(device, non_blocking=True)
        lr_now = cfg.train.lr

        with autocast():
            cond_total, cond_logs = flow_student_losses(student_ddp, a, b, cfg.train, t_scale)
        scaler.scale(cond_total / accum).backward()

        with autocast():
            part_total, part_logs, _ = objective.losses(student_ddp, reverse_ddp, a, b)
        scaler.scale(part_total / accum).backward()

        if step % accum == 0:
            scaler.unscale_(opt_student)
            scaler.unscale_(opt_reverse)
            if cfg.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in student.parameters() if p.requires_grad], cfg.train.grad_clip)
            scaler.step(opt_student)
            scaler.step(opt_reverse)
            scaler.update()
            opt_student.zero_grad(set_to_none=True)
            opt_reverse.zero_grad(set_to_none=True)
            ema.update(student)

        total_val = float(cond_total.detach()) + float(part_total.detach())
        meters["loss"].update(total_val)
        meters["cond"].update(float(cond_logs["loss_cond"]))
        meters["cycle"].update(float(part_logs["loss_cycle"]))
        meters["hist"].update(float(part_logs["loss_hist"]))
        meters["hf"].update(float(part_logs["loss_hf"]))
        meters["bright"].update(float(part_logs["loss_bright"]))
        meters["vessel"].update(float(part_logs["loss_vessel"]))
        progress.update(1)

        if step % cfg.train.log_every == 0 and main:
            logger.log({
                "step": step, "epoch": step, "loss": meters["loss"].avg,
                "loss_cond": meters["cond"].avg, "loss_cycle": meters["cycle"].avg,
                "loss_hist": meters["hist"].avg, "loss_hf": meters["hf"].avg,
                "loss_bright": meters["bright"].avg, "loss_vessel": meters["vessel"].avg,
                "b_hat_mean": float(part_logs["b_hat_mean"]),
                "b_hat_std": float(part_logs["b_hat_std"]),
                "lr": lr_now, "sec": time.time() - started,
            })
            for m in meters.values():
                m.reset()

        if step % cfg.train.save_every == 0:
            barrier()
            if main:
                path = _save(ckpt_dir, student, ema, opt_student, step, step, cfg,
                             teacher_ckpt, teacher_step, flow_cfg, reverse, opt_reverse)
                print(f"\n[fm] checkpoint -> {path}", flush=True)
            _preview(student, ema, val_batch, device, out_dir, step, cfg, t_scale, autocast)
            barrier()

    barrier()
    if main:
        _save(ckpt_dir, student, ema, opt_student, step, step, cfg,
              teacher_ckpt, teacher_step, flow_cfg, reverse, opt_reverse)
        logger.close()
    progress.close()
    cleanup()
    return out_dir


def main() -> None:
    out_dir = train(parse_args())
    print(f"done -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
