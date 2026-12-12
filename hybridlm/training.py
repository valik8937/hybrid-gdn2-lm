"""Training loop. Root train.py is a thin CLI wrapper around this module.

Defaults target 2x T4 (16GB): FP16 autocast, per-device micro-batch
2x2048 tokens, grad accumulation to ~65k tokens/step (adjust for 1 GPU).
Micro-batch 4 OOMs on T4 (verified); use --grad-checkpoint if needed.
"""

import argparse
import contextlib
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .checkpoint import load_checkpoint, save_checkpoint as write_checkpoint
from .config import GPTConfig
from .data import sample_batch
from .memory import format_memory, reset_peak_stats
from .model import GPT
from .optim import build_optimizers, set_lr, step_optimizers, zero_grads


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--tokens", type=int, default=600_000_000,
                    help="planned total training tokens (sets LR schedule length)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="override planned optimizer steps (e.g. for smoke tests)")
    ap.add_argument("--time-budget-minutes", type=float, default=None,
                    help="stop and save a checkpoint after this many minutes")
    ap.add_argument("--batch-size", type=int, default=2,
                    help="sequences per device per micro-step (4 OOMs on T4)")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layer", type=int, default=28)
    ap.add_argument("--n-head", type=int, default=8)
    ap.add_argument("--n-kv-head", type=int, default=2)
    ap.add_argument("--intermediate-size", type=int, default=1408)
    ap.add_argument("--vocab-size", type=int, default=49152)
    ap.add_argument("--softmax-every", type=int, default=4)
    ap.add_argument("--linear-variant", default="kda_plus",
                    choices=["kda_plus", "gdn2", "gdn"])
    ap.add_argument("--core-dtype", default="auto", choices=["auto", "fp32", "fp16"],
                    help="GEMM dtype inside the delta core (auto = follow autocast)")
    ap.add_argument("--gdn-solver", default="neumann", choices=["neumann", "triangular"])
    ap.add_argument("--core-impl", default="auto", choices=["auto", "pytorch", "fla"],
                    help="auto: FLA Triton kernels for gdn2 if installed, else PyTorch")
    return ap.parse_args(argv)


def get_lr(step, total_steps, warmup_steps, base_lr, min_lr):
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    if total_steps <= warmup_steps:
        return min_lr
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def run_training(args):
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        if distributed:
            dist.init_process_group("nccl")
    else:
        device = torch.device("cpu")
        distributed = False
    is_main = rank == 0

    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[
        args.dtype
    ]
    use_amp = device.type == "cuda" and amp_dtype is not None
    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp and amp_dtype == torch.float16
    )

    for fname in ("train.bin", "val.bin"):
        fpath = os.path.join(args.data_dir, fname)
        if not os.path.exists(fpath):
            raise SystemExit(
                f"Missing {fpath}. Data is not in git and does not survive a "
                f"fresh Kaggle session — run first:\n"
                f"  python3 prepare_data.py --tokens 20000000   # small smoke set\n"
                f"  python3 prepare_data.py --tokens 700000000  # full set"
            )

    train_data = np.memmap(
        os.path.join(args.data_dir, "train.bin"), dtype=np.uint16, mode="r"
    )
    val_data = np.memmap(
        os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r"
    )
    rng = np.random.default_rng(args.seed + rank)

    cfg = GPTConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        intermediate_size=args.intermediate_size,
        max_seq_len=args.seq_len,
        softmax_every=args.softmax_every,
        linear_variant=args.linear_variant,
        core_dtype=args.core_dtype,
        core_impl=args.core_impl,
        gdn_solver=args.gdn_solver,
        grad_checkpoint=args.grad_checkpoint,
    )
    model = GPT(cfg).to(device)
    if distributed:
        model = DDP(model, device_ids=[local_rank])
    raw_model = model.module if distributed else model
    if is_main:
        print(f"params: {raw_model.num_params() / 1e6:.1f}M "
              f"(layers={cfg.n_layer}, d={cfg.d_model}, seq={args.seq_len})", flush=True)
        print(f"device={device} world={world_size} dtype={args.dtype}", flush=True)

    optimizers = build_optimizers(
        raw_model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        kind=args.optimizer,
        momentum=args.muon_momentum,
    )

    tokens_per_step = (
        args.batch_size * args.seq_len * args.grad_accum * max(world_size, 1)
    )
    total_steps = (
        args.max_steps
        if args.max_steps is not None
        else max(1, args.tokens // tokens_per_step)
    )
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    min_lr = args.lr * args.min_lr_ratio
    if is_main:
        print(f"planned steps={total_steps} tokens/step={tokens_per_step:,} "
              f"total tokens={total_steps * tokens_per_step / 1e9:.2f}B", flush=True)

    start_step = 0
    if args.resume:
        ckpt = load_checkpoint(args.resume, map_location=device)
        raw_model.load_state_dict(ckpt["model"])
        opt_states = ckpt.get("optimizers") or [ckpt["optimizer"]]
        for opt, state in zip(optimizers, opt_states):
            opt.load_state_dict(state)
        scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"]
        total_steps = ckpt.get("total_steps", total_steps)
        if is_main:
            print(f"resumed from step {start_step}", flush=True)

    def save(step):
        if not is_main:
            return
        path = os.path.join(args.out_dir, "last.pt")
        write_checkpoint(path, raw_model, optimizers, scaler, step, total_steps, cfg)
        print(f"saved {path} at step {step}", flush=True)

    @torch.no_grad()
    def evaluate():
        was_training = raw_model.training
        raw_model.eval()
        val_rng = np.random.default_rng(42)
        losses = []
        for _ in range(20):
            x, y = sample_batch(val_data, args.batch_size, args.seq_len, val_rng, device)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                _, loss = model(x, y)
            losses.append(loss.item())
        if was_training:
            raw_model.train()
        return float(np.mean(losses))

    model.train()
    reset_peak_stats(device)
    t_start = time.time()
    tokens_seen = 0
    loss_accum = 0.0
    loss_count = 0
    deadline = (
        t_start + args.time_budget_minutes * 60 if args.time_budget_minutes else None
    )

    for step in range(start_step, total_steps):
        lr = get_lr(step, total_steps, warmup_steps, args.lr, min_lr)
        set_lr(optimizers, lr)

        for micro in range(args.grad_accum):
            x, y = sample_batch(train_data, args.batch_size, args.seq_len, rng, device)
            # Only the last micro-step all-reduces gradients under DDP.
            sync_ctx = (
                model.no_sync()
                if distributed and micro < args.grad_accum - 1
                else contextlib.nullcontext()
            )
            with sync_ctx:
                with torch.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=use_amp
                ):
                    _, loss = model(x, y)
                loss_accum += loss.item()  # log the true (unscaled) loss
                loss_count += 1
                scaler.scale(loss / args.grad_accum).backward()
            tokens_seen += args.batch_size * args.seq_len * max(world_size, 1)

        if args.grad_clip > 0:
            for opt in optimizers:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        step_optimizers(optimizers, scaler)
        zero_grads(optimizers)

        if is_main and args.log_every > 0 and (step + 1) % args.log_every == 0:
            elapsed = time.time() - t_start
            avg_loss = loss_accum / max(loss_count, 1)
            print(
                f"step {step + 1}/{total_steps} loss {avg_loss:.4f} "
                f"lr {lr:.2e} tok/s {tokens_seen / max(elapsed, 1e-9):,.0f} "
                f"elapsed {elapsed / 60:.1f}min | {format_memory(device)}",
                flush=True,
            )
            loss_accum = 0.0
            loss_count = 0

        if args.eval_every > 0 and (step + 1) % args.eval_every == 0:
            val_loss = evaluate()  # all ranks evaluate to stay in sync under DDP
            if is_main:
                print(f"val loss @ step {step + 1}: {val_loss:.4f}", flush=True)

        if args.save_every > 0 and (step + 1) % args.save_every == 0:
            save(step + 1)
        if step + 1 == total_steps:
            save(step + 1)

        if deadline is not None and time.time() > deadline:
            if is_main:
                print("time budget reached, stopping", flush=True)
            save(step + 1)
            break

    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    if is_main:
        print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)


def main(argv=None):
    run_training(parse_args(argv))
