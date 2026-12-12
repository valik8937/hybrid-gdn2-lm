"""Optimizer factory: Muon gets whole 2D matrices, AdamW the rest."""

import torch

from hybridlm import GPT, GPTConfig
from hybridlm.optim import build_optimizers, set_lr, step_optimizers, zero_grads

try:
    from test_model import tiny_config
except ImportError:  # when run as tests.test_optim under pytest
    from tests.test_model import tiny_config


def test_muon_factory_and_step():
    torch.manual_seed(0)
    model = GPT(tiny_config())
    opts = build_optimizers(model, lr=3e-3, weight_decay=0.1, kind="muon")
    names = [type(o).__name__ for o in opts]
    if hasattr(torch.optim, "Muon"):
        assert names == ["Muon", "AdamW"], names
        muon_params = opts[0].param_groups[0]["params"]
        assert all(p.ndim == 2 for p in muon_params)
        assert all(p is not model.tok_emb.weight for p in muon_params)
    else:
        assert names == ["AdamW"], names

    set_lr(opts, 1e-3)
    idx = torch.randint(0, 1000, (2, 37))
    _, loss = model(idx, idx)
    loss.backward()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    step_optimizers(opts, scaler)
    zero_grads(opts)
    print(f"OK optimizer factory ({names}) + step, loss={loss.item():.3f}")
