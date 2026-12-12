"""Token mixers: softmax GQA attention and gated delta-rule linear attention.

Both modules share the interface forward(x: (B, T, d_model)) -> (B, T, d_model),
so Block can swap them by layer index (see model.py / GPTConfig.softmax_every).

GatedDeltaAttention implements three delta-rule variants behind one interface
(cfg.linear_variant):
  * "gdn"      original Gated DeltaNet (arXiv:2412.06464): scalar decay +
               scalar (tied) erase/write gate per head.
  * "gdn2"     Gated DeltaNet-2 (arXiv:2605.22791): channel-wise decay and
               decoupled channel-wise erase (key-side) / write (value-side)
               gates. NOTE: asymmetric erasure is non-normal and can amplify
               the recurrent state on long contexts (arXiv:2611.34051).
  * "kda_plus" KDA+ (arXiv:2611.34051, default): GDN-2 gates with symmetric
               erasure (u = sqrt(b) * k used for both read and modify) plus
               a decay-regulated residual write. Non-expansive propagation:
               state norm cannot grow without new writes.

All variants run through the WY-normalized chunkwise core
(linear_attention.delta_chunkwise_wy): cumulative decay is absorbed into
scaled keys with a mid-chunk log reference, GEMMs run in cfg.core_dtype
("auto" follows the projection dtype, i.e. FP16 tensor cores under CUDA
autocast on T4), cumulative log-decay and the recurrent state stay FP32.
Stabilization for the FP16 path: per-step log-decay is clamped below
(alpha >= exp(-1)) and chunk size drops to 16, which keeps every scaled
factor inside FP16 range (verified against the FP32 recurrent reference
in tests: ~0.06% RMS output error). The triangular system is solved by a
matmul-only Neumann/doubling inverse, avoiding many small
solve_triangular calls on CUDA.

Gate projections for gdn2/kda_plus use a shared low-rank trunk
(d_model -> gate_rank -> heads) instead of three full projections;
this follows the sensitivity-allocation finding of Muir (arXiv:2611.08376)
that erase gates tolerate much lower rank than writes.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GPTConfig
from .kernels.fla_backend import try_gdn2_fla
from .linear_attention import delta_chunkwise_batched, delta_chunkwise_wy
from .norms import RMSNorm
from .rope import apply_rope, rope_cos_sin


def repeat_kv(x, n_rep):
    """x: (B, T, Hkv, D) -> (B, T, Hkv*n_rep, D)."""
    if n_rep == 1:
        return x
    B, T, Hkv, D = x.shape
    x = x[:, :, :, None, :].expand(B, T, Hkv, n_rep, D)
    return x.reshape(B, T, Hkv * n_rep, D)


class SoftmaxAttention(nn.Module):
    """Grouped-query causal softmax attention with RoPE (standard SDPA)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * cfg.head_dim, cfg.d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        cfg = self.cfg
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim)

        cos, sin = rope_cos_sin(T, self.head_dim, cfg.rope_theta, x.device)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        n_rep = self.n_head // self.n_kv_head
        k = repeat_kv(k, n_rep)
        v = repeat_kv(v, n_rep)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
        return self.o_proj(y)


class GatedDeltaAttention(nn.Module):
    """Delta-rule linear attention layer (variant selected by cfg.linear_variant)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.linear_variant in ("gdn", "gdn2", "kda_plus"), cfg.linear_variant
        assert cfg.core_dtype in ("auto", "fp32", "fp16"), cfg.core_dtype
        assert cfg.core_impl in ("auto", "pytorch", "fla"), cfg.core_impl
        assert cfg.gdn_solver in ("neumann", "triangular"), cfg.gdn_solver
        self.cfg = cfg
        self.variant = cfg.linear_variant
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        d = cfg.d_model
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.gate_proj = nn.Linear(d, d, bias=False)  # SiLU output gate
        self.out_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)

        if cfg.conv_kernel > 0:
            self.conv_q = nn.Conv1d(
                d, d, cfg.conv_kernel, groups=d, bias=True, padding=0
            )
            self.conv_k = nn.Conv1d(
                d, d, cfg.conv_kernel, groups=d, bias=True, padding=0
            )
            self.conv_v = nn.Conv1d(
                d, d, cfg.conv_kernel, groups=d, bias=True, padding=0
            )
        else:
            self.conv_q = self.conv_k = self.conv_v = None

        if self.variant == "gdn":
            self.alpha_proj = nn.Linear(d, cfg.n_head, bias=True)
            self.beta_proj = nn.Linear(d, cfg.n_head, bias=True)
            with torch.no_grad():
                self.alpha_proj.bias.fill_(2.0)  # sigmoid(2) ~= 0.88 decay
                self.beta_proj.bias.fill_(0.0)  # sigmoid(0) = 0.5 write
            self.gate_in = self.erase_head = self.write_head = self.decay_head = None
        else:
            self.alpha_proj = self.beta_proj = None
            r = cfg.gate_rank
            self.gate_in = nn.Linear(d, r, bias=False)
            self.erase_head = nn.Linear(r, cfg.n_head * cfg.head_dim, bias=True)
            self.write_head = nn.Linear(r, cfg.n_head * cfg.head_dim, bias=True)
            self.decay_head = nn.Linear(r, cfg.n_head * cfg.head_dim, bias=True)
            # Log-decay parameterization (GDN-2 eq. 12):
            #   g = -exp(A_log) * softplus(W_f x + dt_bias), alpha = exp(g)
            a_log = torch.empty(cfg.n_head, cfg.head_dim)
            a_log.uniform_(0.0, math.log(16.0))  # exp(A_log) in [1, 16]
            self.A_log = nn.Parameter(a_log)
            dt = torch.exp(
                torch.empty(cfg.n_head * cfg.head_dim).uniform_(
                    math.log(0.001), math.log(0.1)
                )
            )
            dt_bias = torch.log(torch.expm1(dt))  # inverse softplus
            self.dt_bias = nn.Parameter(dt_bias)

    def _short_conv(self, x, conv):
        if conv is None:
            return x
        y = x.transpose(1, 2)  # (B, D, T)
        y = F.pad(y, (conv.kernel_size[0] - 1, 0))
        y = conv(y)
        return F.silu(y.transpose(1, 2))

    def _resolve_core_dtype(self, proj_dtype):
        if self.cfg.core_dtype == "fp32":
            return torch.float32
        if self.cfg.core_dtype == "fp16":
            return torch.float16
        # auto: follow projection dtype (FP16 under CUDA autocast, else FP32)
        return proj_dtype if proj_dtype in (torch.float16, torch.bfloat16) else torch.float32

    def forward(self, x):
        B, T, _ = x.shape
        H, Dh = self.n_head, self.head_dim
        q = self._short_conv(self.q_proj(x), self.conv_q).view(B, T, H, Dh)
        k = self._short_conv(self.k_proj(x), self.conv_k).view(B, T, H, Dh)
        v = self._short_conv(self.v_proj(x), self.conv_v).view(B, T, H, Dh)

        proj_dtype = q.dtype
        q_unit = F.normalize(q.float(), dim=-1).to(proj_dtype)
        k_unit = F.normalize(k.float(), dim=-1).to(proj_dtype)
        q_scaled = q_unit * (Dh**-0.5)

        compute_dtype = self._resolve_core_dtype(proj_dtype)
        is_half = compute_dtype in (torch.float16, torch.bfloat16)
        chunk_size = (
            min(self.cfg.gdn_chunk_size, 16) if is_half else self.cfg.gdn_chunk_size
        )
        decay_floor = -1.0 if is_half else self.cfg.decay_log_min

        erase_bthd = write_bthd = log_decay_bthd = None
        if self.variant == "gdn":
            alpha = torch.sigmoid(self.alpha_proj(x).float())  # (B,T,H)
            beta = torch.sigmoid(self.beta_proj(x).float())
            log_decay = torch.log(alpha.clamp_min(1e-6)).clamp_min(decay_floor)
            log_decay = log_decay.unsqueeze(-1).transpose(1, 2)  # (B,H,T,1)
            erase = beta.unsqueeze(-1).transpose(1, 2)  # (B,H,T,1) broadcast
            write = beta.unsqueeze(-1).transpose(1, 2)
            symmetric = False
        else:
            trunk = self.gate_in(x.float())
            erase_bthd = torch.sigmoid(self.erase_head(trunk)).view(B, T, H, Dh)
            write_bthd = torch.sigmoid(self.write_head(trunk)).view(B, T, H, Dh)
            decay_raw = self.decay_head(trunk).view(B, T, H, Dh)
            log_decay_bthd = -torch.exp(self.A_log)[None, None] * F.softplus(
                decay_raw + self.dt_bias.view(H, Dh)
            )
            log_decay_bthd = log_decay_bthd.clamp_min(decay_floor)
            log_decay = log_decay_bthd.transpose(1, 2)
            erase = erase_bthd.transpose(1, 2)
            write = write_bthd.transpose(1, 2)
            symmetric = self.variant == "kda_plus"

        y = None
        if (
            self.variant == "gdn2"
            and self.cfg.core_impl in ("auto", "fla")
            and x.is_cuda
        ):
            # Fused Triton kernels via flash-linear-attention (q unscaled;
            # the kernel applies scale). Falls back to batched PyTorch on
            # any failure (handled inside try_gdn2_fla).
            y_bthd = try_gdn2_fla(
                q_unit,
                k_unit,
                v,
                log_decay_bthd,
                erase_bthd,
                write_bthd,
                scale=float(Dh**-0.5),
            )
            if y_bthd is not None:
                y = y_bthd.transpose(1, 2)  # (B,H,T,Dh)

        if y is None:
            if self.cfg.gdn_solver == "neumann":
                y, _ = delta_chunkwise_batched(
                    q_scaled.transpose(1, 2),
                    k_unit.transpose(1, 2),
                    v.transpose(1, 2),
                    log_decay,
                    erase,
                    write,
                    symmetric=symmetric,
                    chunk_size=chunk_size,
                    compute_dtype=compute_dtype,
                )
            else:
                y, _ = delta_chunkwise_wy(
                    q_scaled.transpose(1, 2),
                    k_unit.transpose(1, 2),
                    v.transpose(1, 2),
                    log_decay,
                    erase,
                    write,
                    symmetric=symmetric,
                    chunk_size=chunk_size,
                    checkpoint_chunks=self.cfg.gdn_checkpoint_chunks,
                    compute_dtype=compute_dtype,
                    solver=self.cfg.gdn_solver,
                )

        y = y.transpose(1, 2).contiguous().view(B, T, H, Dh)  # (B,T,H,Dh)
        y = self.out_norm(y)
        gate = F.silu(self.gate_proj(x)).view(B, T, H, Dh)
        y = (y * gate).reshape(B, T, H * Dh)
        return self.o_proj(y.to(x.dtype))
