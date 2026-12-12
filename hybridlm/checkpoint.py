"""Atomic checkpoint save/load shared by train.py and generate.py."""

import os
from dataclasses import asdict

import torch


def save_checkpoint(path, model, optimizer, scaler, step, total_steps, cfg):
    """`optimizer` may be one optimizer or a list (e.g. Muon + AdamW)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    if isinstance(optimizer, (list, tuple)):
        opt_states = [opt.state_dict() for opt in optimizer]
    else:
        opt_states = [optimizer.state_dict()]
    torch.save(
        {
            "model": model.state_dict(),
            "optimizers": opt_states,
            "scaler": scaler.state_dict(),
            "step": step,
            "total_steps": total_steps,
            "config": asdict(cfg),
        },
        tmp,
    )
    os.replace(tmp, path)


def load_checkpoint(path, map_location="cpu"):
    """Our own checkpoints: contains tensors + plain dicts/ints."""
    return torch.load(path, map_location=map_location, weights_only=False)
