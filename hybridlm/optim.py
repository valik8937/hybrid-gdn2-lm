"""Optimizer factory: Muon for 2D hidden matrices, AdamW for the rest.

Rationale (Dec 2026 evidence):
  * BabyLM 2025 (arXiv:2511.05560) and the small-LM factorial study
    (arXiv:2611.24540) both find Muon among the largest gains at fixed
    token budget in low-resource/small-model regimes.
  * torch.optim.Muon ships in modern PyTorch; with
    adjust_lr_fn="match_rms_adamw" it reuses the AdamW-tuned LR schedule
    (Moonshot scaling), so our cosine schedule applies unchanged.
  * Embeddings (tied lm_head), biases, norms, conv weights and the special
    gate parameters (A_log, dt_bias) stay on AdamW, following standard
    Muon practice. All Muon matrices are whole Linear weights (never
    per-head blocks), per the silent-failure analysis in arXiv:2612.08388.
If the installed PyTorch has no Muon, we fall back to AdamW everywhere.
"""

import torch


def _dedup_named_params(model):
    seen = dict()
    for name, p in model.named_parameters():
        if id(p) not in seen:
            seen[id(p)] = (name, p)
    return list(seen.values())


def _adamw(groups_spec, lr):
    """groups_spec: list of (params, weight_decay) -> AdamW optimizer."""
    groups = [
        {"params": params, "weight_decay": wd}
        for params, wd in groups_spec
        if params
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=False)


def build_optimizers(model, lr, weight_decay, kind="muon", momentum=0.95):
    """Return a list of optimizers (usually [Muon, AdamW] or [AdamW])."""
    named = _dedup_named_params(model)

    if kind == "muon" and hasattr(torch.optim, "Muon"):
        muon_params, adam_decay, adam_plain = [], [], []
        for name, p in named:
            if name == "tok_emb.weight" or name.endswith(("A_log", "dt_bias")):
                adam_plain.append(p)
            elif p.ndim == 2:
                muon_params.append(p)
            elif p.ndim == 3:  # depthwise conv kernels
                adam_decay.append(p)
            else:
                adam_plain.append(p)
        try:
            muon = torch.optim.Muon(
                muon_params,
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                nesterov=True,
                adjust_lr_fn="match_rms_adamw",
            )
        except (TypeError, ValueError):
            muon = torch.optim.Muon(
                muon_params,
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                nesterov=True,
            )
        adam = _adamw([(adam_decay, weight_decay), (adam_plain, 0.0)], lr)
        print(f"optimizer: Muon({len(muon_params)} matrices) + AdamW", flush=True)
        return [muon, adam]

    if kind == "muon":
        print("WARNING: torch.optim.Muon unavailable, falling back to AdamW", flush=True)
    decay = [p for _, p in named if p.ndim >= 2]
    plain = [p for _, p in named if p.ndim < 2]
    return [_adamw([(decay, weight_decay), (plain, 0.0)], lr)]


def set_lr(optimizers, lr):
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = lr


def zero_grads(optimizers):
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)


def step_optimizers(optimizers, scaler):
    """Step every optimizer under one GradScaler (update scaler once)."""
    for opt in optimizers:
        scaler.step(opt)
    scaler.update()
