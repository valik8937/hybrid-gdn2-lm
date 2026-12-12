"""Chunked linear cross-entropy without materializing full logits.

F.cross_entropy(lm_head(x)) on (tokens x vocab) logits is a major memory
sink: fp16 logits + fp32 log_softmax copies + gradients can exceed several
GB at seq=2048. This autograd Function computes the loss in token chunks
in the forward pass (no graph retained) and recomputes each chunk's logits
in the backward pass, Liger-style. Peak extra memory is one chunk.

Math is identical to F.cross_entropy(F.linear(hidden, weight), targets)
with mean reduction; gradients flow to hidden and weight.
"""

import torch
import torch.nn.functional as F


class _ChunkedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_tokens):
        # hidden: (..., D); weight: (V, D); targets: (...) int64
        orig_hidden_dtype = hidden.dtype
        orig_weight_dtype = weight.dtype
        use_half = (
            hidden.dtype in (torch.float16, torch.bfloat16)
            or weight.dtype in (torch.float16, torch.bfloat16)
            or torch.is_autocast_enabled()
        )
        compute_dtype = torch.float16 if use_half else torch.float32

        h = hidden.reshape(-1, hidden.shape[-1])
        y = targets.reshape(-1)
        total_loss = h.new_zeros((), dtype=torch.float32)
        for s in range(0, h.shape[0], chunk_tokens):
            hc = h[s : s + chunk_tokens].to(compute_dtype)
            logits = F.linear(hc, weight.to(compute_dtype))
            total_loss = total_loss + F.cross_entropy(
                logits.float(), y[s : s + chunk_tokens], reduction="sum"
            )
        loss = total_loss / h.shape[0]

        ctx.save_for_backward(hidden, weight, targets)
        ctx.chunk_tokens = chunk_tokens
        ctx.compute_dtype = compute_dtype
        ctx.hidden_shape = hidden.shape
        ctx.orig_hidden_dtype = orig_hidden_dtype
        ctx.orig_weight_dtype = orig_weight_dtype
        ctx.set_materialize_grads(False)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, targets = ctx.saved_tensors
        if grad_output is None:
            return None, None, None, None
        compute_dtype = ctx.compute_dtype
        chunk_tokens = ctx.chunk_tokens

        h = hidden.reshape(-1, hidden.shape[-1])
        y = targets.reshape(-1)
        w16 = weight.to(compute_dtype)
        grad_h = torch.zeros_like(h, dtype=torch.float32)
        grad_w = torch.zeros_like(weight, dtype=torch.float32)
        scale = grad_output.float() / h.shape[0]

        for s in range(0, h.shape[0], chunk_tokens):
            hc16 = h[s : s + chunk_tokens].to(compute_dtype)
            logits = F.linear(hc16, w16).float()
            probs = torch.softmax(logits, dim=-1)
            grad_logits = probs  # modified in place below
            grad_logits.scatter_add_(
                1,
                y[s : s + chunk_tokens].unsqueeze(1),
                torch.full_like(
                    grad_logits[:, :1], -1.0
                ).expand_as(grad_logits[:, :1]),
            )
            grad_logits = grad_logits * scale
            g16 = grad_logits.to(compute_dtype)
            grad_h[s : s + chunk_tokens] = (g16 @ w16).float()
            grad_w += (g16.transpose(0, 1) @ hc16).float()

        return (
            grad_h.view(ctx.hidden_shape).to(ctx.orig_hidden_dtype),
            grad_w.to(ctx.orig_weight_dtype),
            None,
            None,
        )


def chunked_linear_cross_entropy(hidden, weight, targets, chunk_tokens=1024):
    """Mean cross-entropy of linear(hidden, weight) vs targets, chunked."""
    return _ChunkedLinearCE.apply(hidden, weight, targets, chunk_tokens)
