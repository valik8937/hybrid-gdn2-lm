"""Chunked linear CE must match F.cross_entropy(F.linear(...)) in loss+grads."""

import torch
import torch.nn.functional as F

from hybridlm.losses import chunked_linear_cross_entropy


def test_chunked_ce_matches_reference():
    torch.manual_seed(0)
    B, T, D, V = 2, 37, 16, 101
    h0 = torch.randn(B, T, D)
    w0 = torch.randn(V, D) * 0.5
    y = torch.randint(0, V, (B, T))

    h1 = h0.clone().requires_grad_(True)
    w1 = w0.clone().requires_grad_(True)
    loss_ref = F.cross_entropy(F.linear(h1, w1).view(-1, V), y.view(-1))
    loss_ref.backward()

    h2 = h0.clone().requires_grad_(True)
    w2 = w0.clone().requires_grad_(True)
    loss_new = chunked_linear_cross_entropy(h2, w2, y, chunk_tokens=16)
    loss_new.backward()

    assert torch.allclose(loss_ref, loss_new, atol=1e-6), (loss_ref, loss_new)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5), "hidden grad mismatch"
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5), "weight grad mismatch"
    print("OK chunked linear CE == reference CE (loss + grads)")
