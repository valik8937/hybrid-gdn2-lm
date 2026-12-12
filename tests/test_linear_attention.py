"""Linear attention cores: chunkwise forms must match recurrent references."""

import torch
import torch.nn.functional as F

from hybridlm.linear_attention import (
    delta_chunkwise,
    delta_chunkwise_batched,
    delta_chunkwise_wy,
    delta_recurrent,
    gated_delta_chunkwise,
    gated_delta_recurrent,
)


def _check(make_tensors, recurrent, chunkwise, label):
    base = make_tensors()
    a = [t.detach().clone().requires_grad_(True) for t in base]
    out_r, state_r = recurrent(*a)
    (out_r.pow(2).sum() + state_r.pow(2).sum()).backward()
    grads_r = [t.grad.clone() for t in a]

    b = [t.detach().clone().requires_grad_(True) for t in base]
    out_c, state_c = chunkwise(*b)
    (out_c.pow(2).sum() + state_c.pow(2).sum()).backward()
    grads_c = [t.grad.clone() for t in b]

    assert torch.allclose(out_r, out_c, atol=1e-5), f"{label} forward mismatch"
    assert torch.allclose(state_r, state_c, atol=1e-5), f"{label} state mismatch"
    for gr, gc in zip(grads_r, grads_c):
        assert torch.allclose(gr, gc, atol=1e-5), f"{label} grad mismatch"
    print(f"OK {label}")


def test_scalar_chunkwise_matches_recurrent():
    torch.manual_seed(0)
    B, H, T, D = 2, 3, 37, 8

    def make():
        return [
            F.normalize(torch.randn(B, H, T, D), dim=-1) * (D**-0.5),
            F.normalize(torch.randn(B, H, T, D), dim=-1),
            torch.randn(B, H, T, D),
            torch.sigmoid(torch.randn(B, H, T)),
            torch.sigmoid(torch.randn(B, H, T)),
        ]

    _check(
        make,
        gated_delta_recurrent,
        lambda *a: gated_delta_chunkwise(*a, chunk_size=16),
        "scalar GDN chunkwise == recurrent",
    )


def _gen_make(B=2, H=2, T=37, D=8):
    def make():
        return [
            F.normalize(torch.randn(B, H, T, D), dim=-1) * (D**-0.5),
            F.normalize(torch.randn(B, H, T, D), dim=-1),
            torch.randn(B, H, T, D),
            -F.softplus(torch.randn(B, H, T, D)) * 0.5,  # log-decay <= 0
            torch.sigmoid(torch.randn(B, H, T, D)),  # erase
            torch.sigmoid(torch.randn(B, H, T, D)),  # write
        ]

    return make


def test_gdn2_chunkwise_matches_recurrent():
    torch.manual_seed(0)
    _check(
        _gen_make(),
        lambda *a: delta_recurrent(*a, symmetric=False),
        lambda *a: delta_chunkwise(*a, symmetric=False, chunk_size=16),
        "GDN-2 chunkwise == recurrent",
    )


def test_kdaplus_chunkwise_matches_recurrent():
    torch.manual_seed(0)
    _check(
        _gen_make(),
        lambda *a: delta_recurrent(*a, symmetric=True),
        lambda *a: delta_chunkwise(*a, symmetric=True, chunk_size=16),
        "KDA+ chunkwise == recurrent",
    )


def test_kdaplus_checkpoint_chunks_match():
    torch.manual_seed(0)
    _check(
        _gen_make(),
        lambda *a: delta_recurrent(*a, symmetric=True),
        lambda *a: delta_chunkwise(
            *a, symmetric=True, chunk_size=16, checkpoint_chunks=True
        ),
        "KDA+ checkpointed chunks == recurrent",
    )


def test_wy_chunkwise_matches_recurrent():
    torch.manual_seed(0)
    for symmetric in (False, True):
        _check(
            _gen_make(),
            lambda *a: delta_recurrent(*a, symmetric=symmetric),
            lambda *a: delta_chunkwise_wy(
                *a, symmetric=symmetric, chunk_size=16, solver="neumann"
            ),
            f"WY {'KDA+' if symmetric else 'GDN-2'} chunkwise == recurrent",
        )


def test_wy_fp16_error_small():
    # FP16 GEMMs with stabilized settings (chunk 16, log-decay >= -1):
    # error vs FP32 recurrent reference must stay at sub-percent RMS level.
    torch.manual_seed(5)
    B, H, T, D = 2, 4, 512, 32
    base = [
        F.normalize(torch.randn(B, H, T, D), dim=-1) * (D**-0.5),
        F.normalize(torch.randn(B, H, T, D), dim=-1),
        torch.randn(B, H, T, D),
        (-F.softplus(torch.randn(B, H, T, D)) * 0.3).clamp_min(-1.0),
        torch.sigmoid(torch.randn(B, H, T, D)),
        torch.sigmoid(torch.randn(B, H, T, D)),
    ]
    for symmetric in (False, True):
        out_r, _ = delta_recurrent(*base, symmetric=symmetric)
        out_c, _ = delta_chunkwise_wy(
            *base,
            symmetric=symmetric,
            chunk_size=16,
            compute_dtype=torch.float16,
            solver="neumann",
        )
        rel = (
            (out_r - out_c.float()).pow(2).mean().sqrt()
            / out_r.pow(2).mean().sqrt()
        ).item()
        assert torch.isfinite(out_c).all() and rel < 0.01, (symmetric, rel)
        print(f"OK WY FP16 symmetric={symmetric} rel RMS error {rel:.4f}")


def test_batched_chunkwise_matches_recurrent():
    torch.manual_seed(0)
    for symmetric in (False, True):
        _check(
            _gen_make(),
            lambda *a: delta_recurrent(*a, symmetric=symmetric),
            lambda *a: delta_chunkwise_batched(
                *a, symmetric=symmetric, chunk_size=16
            ),
            f"batched WY {'KDA+' if symmetric else 'GDN-2'} == recurrent",
        )


def test_batched_fp16_error_small():
    torch.manual_seed(5)
    B, H, T, D = 2, 4, 512, 32
    base = [
        F.normalize(torch.randn(B, H, T, D), dim=-1) * (D**-0.5),
        F.normalize(torch.randn(B, H, T, D), dim=-1),
        torch.randn(B, H, T, D),
        (-F.softplus(torch.randn(B, H, T, D)) * 0.3).clamp_min(-1.0),
        torch.sigmoid(torch.randn(B, H, T, D)),
        torch.sigmoid(torch.randn(B, H, T, D)),
    ]
    for symmetric in (False, True):
        out_r, _ = delta_recurrent(*base, symmetric=symmetric)
        out_c, _ = delta_chunkwise_batched(
            *base,
            symmetric=symmetric,
            chunk_size=16,
            compute_dtype=torch.float16,
        )
        rel = (
            (out_r - out_c.float()).pow(2).mean().sqrt()
            / out_r.pow(2).mean().sqrt()
        ).item()
        assert torch.isfinite(out_c).all() and rel < 0.01, (symmetric, rel)
        print(f"OK batched FP16 symmetric={symmetric} rel RMS error {rel:.4f}")


def test_tied_scalar_gates_reduce_to_gdn():
    torch.manual_seed(1)
    B, H, T, D = 2, 2, 29, 8
    q = F.normalize(torch.randn(B, H, T, D), dim=-1) * (D**-0.5)
    k = F.normalize(torch.randn(B, H, T, D), dim=-1)
    v = torch.randn(B, H, T, D)
    alpha = torch.sigmoid(torch.randn(B, H, T))
    beta = torch.sigmoid(torch.randn(B, H, T))
    log_decay = torch.log(alpha).unsqueeze(-1).expand(B, H, T, D).contiguous()
    erase = beta.unsqueeze(-1).expand(B, H, T, D).contiguous()
    write = beta.unsqueeze(-1).expand(B, H, T, D).contiguous()
    o1, s1 = gated_delta_recurrent(q, k, v, alpha, beta)
    o2, s2 = delta_chunkwise(
        q, k, v, log_decay, erase, write, symmetric=False, chunk_size=16
    )
    assert torch.allclose(o1, o2, atol=1e-5) and torch.allclose(s1, s2, atol=1e-5)
    print("OK tied scalar gates reduce generalized core to original GDN")
