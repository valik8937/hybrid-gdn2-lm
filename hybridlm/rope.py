import torch


def rope_cos_sin(seq_len, head_dim, theta, device):
    """Return (cos, sin) of shape (seq_len, head_dim // 2), float32."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """x: (B, T, H, D); cos/sin: (T, D/2). NeoX-style rotate-half."""
    cos_full = torch.cat([cos, cos], dim=-1).to(x.dtype)
    sin_full = torch.cat([sin, sin], dim=-1).to(x.dtype)
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos_full[None, :, None, :] + rotated * sin_full[None, :, None, :]
