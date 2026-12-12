"""Delta-rule linear attention cores in pure PyTorch.

Two families live here:

1. Scalar-gated Gated DeltaNet (original, arXiv:2412.06464):
   alpha (decay) and beta (erase==write) are scalars per (batch, head).
   `gated_delta_recurrent` / `gated_delta_chunkwise`.

2. Channel-wise gated delta rules with decoupled erase/write gates:
   decay alpha_t is a vector over key channels (log-decay g_t <= 0),
   erase gate b_t over key channels, write gate w_t over value channels.
   `delta_recurrent` / `delta_chunkwise` with `symmetric=False` implement
   Gated DeltaNet-2 (arXiv:2605.22791, eq. 9/10); with `symmetric=True`
   they implement KDA+ (arXiv:2611.34051, eq. 12-14), the stabilized
   variant: erasure uses u = sqrt(b) * k for both reading and modifying
   (symmetric, non-expansive) plus a decay-regulated residual write
   r = sqrt(1 - alpha^2) * (k - u).

Conventions (per head), state S: (d_k, d_v), output o_t = S_t^T q_t:
  asymmetric (GDN-2):  Sbar = D_t S_{t-1}            (D_t = Diag(alpha_t))
                      r_t = Sbar^T (b_t * k_t)
                      S_t = Sbar + k_t (w_t*v_t - r_t)^T
  symmetric (KDA+):   S_t = D_t S_{t-1} + u_t delta_t^T + r_t (w_t*v_t)^T,
                      delta_t = w_t*v_t - (D_t S_{t-1})^T u_t

The chunkwise forms are algebraically identical to the recurrent forms
(verified in tests, including gradients). All computation is plain GEMM /
triangular solves / einsums, so it runs on Turing (T4, sm75) without
custom Triton kernels. Per-channel decay makes naive implementations
materialize (chunk, chunk, d_k) tensors; `checkpoint_chunks=True`
recomputes each chunk in the backward pass to bound activation memory.
"""

import torch
import torch.utils.checkpoint as cp


# ---------------------------------------------------------------------------
# 1) Scalar-gated Gated DeltaNet (original)
# ---------------------------------------------------------------------------

def _zeros_state(batch, heads, d_k, d_v, ref, initial_state=None):
    if initial_state is not None:
        return initial_state.to(dtype=ref.dtype)
    return torch.zeros(
        batch, heads, d_k, d_v, dtype=ref.dtype, device=ref.device
    )


def gated_delta_recurrent(q, k, v, alpha, beta, initial_state=None):
    """Reference scalar-gated form. q,k,v: (B,H,T,D); alpha,beta: (B,H,T)."""
    B, H, T, D = q.shape
    state = _zeros_state(B, H, D, D, q, initial_state)
    outs = []
    for t in range(T):
        state = state * alpha[:, :, t].view(B, H, 1, 1)
        kt = k[:, :, t]
        vt = v[:, :, t]
        pred = torch.einsum("bhd,bhdv->bhv", kt, state)
        u = beta[:, :, t].unsqueeze(-1) * (vt - pred)
        state = state + kt.unsqueeze(-1) * u.unsqueeze(-2)
        outs.append(torch.einsum("bhd,bhdv->bhv", q[:, :, t], state))
    return torch.stack(outs, dim=2), state


def gated_delta_chunkwise(q, k, v, alpha, beta, chunk_size=64, initial_state=None):
    """Chunkwise scalar-gated form (GEMM + triangular solve per chunk)."""
    B, H, T, D = q.shape
    state = _zeros_state(B, H, D, D, q, initial_state)
    outs = []
    log_alpha_all = torch.log(alpha.clamp_min(1e-6))

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        c = end - start
        q_c = q[:, :, start:end]
        k_c = k[:, :, start:end]
        v_c = v[:, :, start:end]
        beta_c = beta[:, :, start:end]

        cumlog = torch.cumsum(log_alpha_all[:, :, start:end], dim=-1)
        decay_from_start = torch.exp(cumlog)

        diff = cumlog.unsqueeze(-1) - cumlog.unsqueeze(-2)
        tril_mask = torch.tril(
            torch.ones(c, c, dtype=torch.bool, device=q.device)
        )
        decay = torch.exp(diff.masked_fill(~tril_mask, -100.0)) * tril_mask

        kdotk = k_c @ k_c.transpose(-1, -2)
        strict_mask = torch.tril(
            torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=-1
        )
        a_mat = decay * kdotk * beta_c.unsqueeze(-1)
        a_mat = a_mat.masked_fill(~strict_mask, 0.0)
        eye = torch.eye(c, dtype=q.dtype, device=q.device)
        system = eye + a_mat

        initial_pred = k_c @ state
        rhs = beta_c.unsqueeze(-1) * (
            v_c - decay_from_start.unsqueeze(-1) * initial_pred
        )
        u = torch.linalg.solve_triangular(system, rhs, upper=False)

        qk = q_c @ k_c.transpose(-1, -2)
        intra = (decay * qk) @ u
        initial_read = decay_from_start.unsqueeze(-1) * (q_c @ state)
        outs.append(initial_read + intra)

        decay_to_end = torch.exp(cumlog[:, :, -1:] - cumlog)
        state = (
            decay_from_start[:, :, -1].view(B, H, 1, 1) * state
            + k_c.transpose(-1, -2) @ (decay_to_end.unsqueeze(-1) * u)
        )

    return torch.cat(outs, dim=2), state


# ---------------------------------------------------------------------------
# 2) Channel-wise gated delta rules: GDN-2 (asymmetric) and KDA+ (symmetric)
# ---------------------------------------------------------------------------

def _derived_keys(k, v, log_decay, erase, write, symmetric):
    """Return (write_key, erase_key, residual_key, target_z, alpha)."""
    alpha = torch.exp(log_decay)
    z = write * v
    if symmetric:
        u = torch.sqrt(erase.clamp(0.0, 1.0)) * k
        residual = torch.sqrt((1.0 - alpha**2).clamp(0.0, 1.0)) * (k - u)
        return u, u, residual, z, alpha
    return k, erase * k, torch.zeros_like(k), z, alpha


def delta_recurrent(
    q, k, v, log_decay, erase, write, symmetric=False, initial_state=None
):
    """Recurrent reference for GDN-2 / KDA+.

    q, k: (B,H,T,Dk); v: (B,H,T,Dv); log_decay, erase: (B,H,T,Dk);
    write: (B,H,T,Dv). log_decay <= 0, erase/write in [0, 1].
    """
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    state = _zeros_state(B, H, Dk, Dv, q, initial_state)
    outs = []
    for t in range(T):
        kt = k[:, :, t]
        vt = v[:, :, t]
        gt = log_decay[:, :, t]
        bt = erase[:, :, t]
        wt = write[:, :, t]
        alpha_t = torch.exp(gt)
        decayed = alpha_t.unsqueeze(-1) * state
        z = wt * vt
        if symmetric:
            u = torch.sqrt(bt.clamp(0.0, 1.0)) * kt
            delta = z - torch.einsum("bhd,bhdv->bhv", u, decayed)
            residual = torch.sqrt((1.0 - alpha_t**2).clamp(0.0, 1.0)) * (kt - u)
            state = (
                decayed
                + u.unsqueeze(-1) * delta.unsqueeze(-2)
                + residual.unsqueeze(-1) * z.unsqueeze(-2)
            )
        else:
            e = bt * kt
            r = torch.einsum("bhd,bhdv->bhv", e, decayed)
            state = decayed + kt.unsqueeze(-1) * (z - r).unsqueeze(-2)
        outs.append(torch.einsum("bhd,bhdv->bhv", q[:, :, t], state))
    return torch.stack(outs, dim=2), state


def _delta_chunk(q_c, k_c, v_c, g_c, erase_c, write_c, state, symmetric):
    """One chunk of the generalized delta rule, in original coordinates.

    Solves for the per-token corrections delta:
      delta_i + sum_{j<i} GramE[erase_i, write_j] delta_j
              + sum_{j<i} GramE[erase_i, resid_j] z_j
              = z_i - (gamma_i * erase_i) . S0
    where GramE[a, b][i, j] = sum_c a_i[c] b_j[c] exp(cumlog_i[c]-cumlog_j[c]).
    All decay ratios are <= 1, so no division by cumulative decay occurs.
    """
    c = q_c.shape[2]
    write_key, erase_key, residual_key, z, alpha = _derived_keys(
        k_c, v_c, g_c, erase_c, write_c, symmetric
    )
    cumlog = torch.cumsum(g_c, dim=2)  # (B,H,C,Dk)
    gamma = torch.exp(cumlog)

    diff = cumlog.unsqueeze(-2) - cumlog.unsqueeze(-3)  # (..., C_i, C_j, Dk)
    device = q_c.device
    tril = torch.tril(
        torch.ones(c, c, dtype=torch.bool, device=device)
    ).view(1, 1, c, c, 1)
    strict = torch.tril(
        torch.ones(c, c, dtype=torch.bool, device=device), diagonal=-1
    ).view(1, 1, c, c, 1)
    decay_incl = torch.exp(diff.masked_fill(~tril, -100.0)) * tril
    decay_strict = decay_incl * strict

    def gram(a, b, dec):
        return torch.einsum("bhic,bhjc,bhijc->bhij", a, b, dec)

    system = torch.eye(c, dtype=q_c.dtype, device=device) + gram(
        erase_key, write_key, decay_strict
    )
    rhs = z - (gamma * erase_key) @ state
    if symmetric:
        rhs = rhs - gram(erase_key, residual_key, decay_strict) @ z
    delta = torch.linalg.solve_triangular(system, rhs, upper=False)

    gamma_q = gamma * q_c
    out = gamma_q @ state
    out = out + gram(q_c, write_key, decay_incl) @ delta
    if symmetric:
        out = out + gram(q_c, residual_key, decay_incl) @ z

    decay_to_end = torch.exp(cumlog[:, :, -1:] - cumlog)  # (B,H,C,Dk)
    state_new = gamma[:, :, -1].unsqueeze(-1) * state
    state_new = state_new + (decay_to_end * write_key).transpose(-1, -2) @ delta
    if symmetric:
        state_new = state_new + (decay_to_end * residual_key).transpose(-1, -2) @ z
    return out, state_new


def delta_chunkwise(
    q,
    k,
    v,
    log_decay,
    erase,
    write,
    symmetric=False,
    chunk_size=64,
    initial_state=None,
    checkpoint_chunks=False,
):
    """Chunkwise form of delta_recurrent (identical outputs and gradients)."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    state = _zeros_state(B, H, Dk, Dv, q, initial_state)
    outs = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        args = (
            q[:, :, start:end],
            k[:, :, start:end],
            v[:, :, start:end],
            log_decay[:, :, start:end],
            erase[:, :, start:end],
            write[:, :, start:end],
            state,
        )
        if checkpoint_chunks and torch.is_grad_enabled():
            out_c, state = cp.checkpoint(
                _delta_chunk, *args, symmetric, use_reentrant=False
            )
        else:
            out_c, state = _delta_chunk(*args, symmetric)
        outs.append(out_c)
    return torch.cat(outs, dim=2), state


# ---------------------------------------------------------------------------
# 3) WY-normalized chunkwise form (fast path used by the model)
# ---------------------------------------------------------------------------

def _neumann_inverse_lower_triangular(t):
    """Inverse of (I + T) for strictly lower-triangular T, via doubling.

    (I + T)^{-1} = sum_{m=0}^{C-1} (-T)^m  (finite series, T nilpotent).
    Doubling: S <- S + P @ S, P <- P @ P with P = (-T)^{2^k}.
    Pure batched GEMM — much faster on CUDA than many small triangular
    solves; identical math in exact arithmetic.
    """
    c = t.shape[-1]
    eye = torch.eye(c, dtype=t.dtype, device=t.device)
    s = eye.expand_as(t).clone()
    p = -t
    power = 1
    while power < c:
        s = s + p @ s
        p = p @ p
        power *= 2
    return s


def _delta_chunk_wy(q_c, k_c, v_c, g_c, erase_c, write_c, state, symmetric,
                    compute_dtype, solver):
    """One WY-normalized chunk. `state` is float32 at chunk boundaries.

    Cumulative decay is absorbed into scaled keys (gamma_i * erase_i and
    write_j / gamma_j with a mid-chunk log reference), so the only big
    operations are plain GEMMs: no (C, C, D) decay-ratio tensor and no
    division by tiny cumulative decays (ratios are formed after scaling).
    """
    B, H, C, Dk = q_c.shape
    write_key, erase_key, residual_key, z, _alpha = _derived_keys(
        k_c.float(), v_c.float(), g_c.float(), erase_c.float(), write_c.float(),
        symmetric,
    )
    cumlog = torch.cumsum(g_c.float(), dim=2)  # (B,H,C,Dk), <= 0
    # Mid-chunk log reference balances the scaled gammas around 1.
    ref = 0.5 * (cumlog[:, :, 0:1, :] + cumlog[:, :, -1:, :])
    gs = torch.exp(cumlog - ref)  # scaled cumulative decay, around 1
    # State in scaled coordinates: S_hat0 = S0 / gs_boundary, gs_boundary=exp(-ref)
    s0_hat = state * torch.exp(ref.squeeze(2)).unsqueeze(-1)

    def scaled(x):
        return x.to(compute_dtype)

    w_norm = scaled(write_key / gs)
    e_bar = scaled(gs * erase_key)
    r_norm = scaled(residual_key / gs) if symmetric else None
    q_g = scaled(gs * q_c.float())
    z_c = scaled(z)
    s0_c = scaled(s0_hat)

    tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=q_c.device))
    strict = torch.tril(
        torch.ones(C, C, dtype=torch.bool, device=q_c.device), diagonal=-1
    )
    t_mat = (e_bar @ w_norm.transpose(-1, -2)).masked_fill(~strict, 0.0)
    rhs = z_c - e_bar @ s0_c
    if symmetric:
        j_mat = (e_bar @ r_norm.transpose(-1, -2)).masked_fill(~strict, 0.0)
        rhs = rhs - j_mat @ z_c

    if solver == "neumann":
        delta = _neumann_inverse_lower_triangular(t_mat) @ rhs
    else:  # triangular solve in fp32
        eye = torch.eye(C, dtype=torch.float32, device=q_c.device)
        delta = torch.linalg.solve_triangular(
            eye + t_mat.float(), rhs.float(), upper=False
        ).to(compute_dtype)

    out = q_g @ s0_c + (q_g @ w_norm.transpose(-1, -2)).masked_fill(~tril, 0.0) @ delta
    if symmetric:
        out = out + (q_g @ r_norm.transpose(-1, -2)).masked_fill(~tril, 0.0) @ z_c

    # End state back in original coordinates, accumulated in fp32.
    s_hat_new = (
        s0_hat
        + w_norm.float().transpose(-1, -2) @ delta.float()
    )
    if symmetric:
        s_hat_new = s_hat_new + r_norm.float().transpose(-1, -2) @ z_c.float()
    state_new = gs[:, :, -1].unsqueeze(-1) * s_hat_new
    return out.to(q_c.dtype), state_new


def delta_chunkwise_wy(
    q,
    k,
    v,
    log_decay,
    erase,
    write,
    symmetric=False,
    chunk_size=64,
    initial_state=None,
    checkpoint_chunks=False,
    compute_dtype=None,
    solver="neumann",
):
    """WY form of delta_recurrent; `compute_dtype` defaults to q.dtype."""
    if compute_dtype is None:
        compute_dtype = q.dtype
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    state = _zeros_state(B, H, Dk, Dv, q, initial_state).float()
    outs = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        args = (
            q[:, :, start:end],
            k[:, :, start:end],
            v[:, :, start:end],
            log_decay[:, :, start:end],
            erase[:, :, start:end],
            write[:, :, start:end],
            state,
        )
        if checkpoint_chunks and torch.is_grad_enabled():
            out_c, state = cp.checkpoint(
                _delta_chunk_wy, *args, symmetric, compute_dtype, solver,
                use_reentrant=False,
            )
        else:
            out_c, state = _delta_chunk_wy(
                *args, symmetric, compute_dtype, solver
            )
        outs.append(out_c)
    return torch.cat(outs, dim=2), state


def delta_chunkwise_batched(
    q,
    k,
    v,
    log_decay,
    erase,
    write,
    symmetric=False,
    chunk_size=64,
    initial_state=None,
    compute_dtype=None,
):
    """WY chunkwise form with all chunks batched into single GEMMs.

    Same math as delta_chunkwise_wy, but the per-chunk Python loop is
    replaced by tensor ops over a (B, H, n_chunks, C, D) grid: Gram
    matrices, the Neumann inverse and output projections are a handful
    of batched GEMM launches for the whole sequence. Only the inter-chunk
    state propagation loops (n_chunks iterations of small matmuls).
    This removes the launch overhead that dominates on CUDA at small
    chunk sizes. State is carried in FP32 at chunk boundaries.
    """
    if compute_dtype is None:
        compute_dtype = q.dtype
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]

    pad = (-T) % chunk_size
    if pad:
        def _pad(x):
            return torch.nn.functional.pad(x, (0, 0, 0, pad))

        q, k, v = _pad(q), _pad(k), _pad(v)
        log_decay = _pad(log_decay)
        erase, write = _pad(erase), _pad(write)
    Tpad = T + pad
    Nc = Tpad // chunk_size
    C = chunk_size

    def chunks(x):
        return x.reshape(B, H, Nc, C, x.shape[-1])

    write_key, erase_key, residual_key, z, _a = _derived_keys(
        k.float(), v.float(), log_decay.float(), erase.float(), write.float(),
        symmetric,
    )
    g_c = chunks(log_decay.float())
    cumlog = torch.cumsum(g_c, dim=3)  # (B,H,Nc,C,Dk)
    ref = 0.5 * (cumlog[:, :, :, 0, :] + cumlog[:, :, :, -1, :])  # (B,H,Nc,Dk)
    gs = torch.exp(cumlog - ref.unsqueeze(3))

    def scaled(x):
        return x.to(compute_dtype)

    w_norm = scaled(chunks(write_key) / gs)
    e_bar = scaled(gs * chunks(erase_key))
    r_norm = scaled(chunks(residual_key) / gs) if symmetric else None
    q_g = scaled(gs * chunks(q.float()))
    z_c = scaled(chunks(z))

    device = q.device
    tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=device))
    strict = torch.tril(
        torch.ones(C, C, dtype=torch.bool, device=device), diagonal=-1
    )
    t_mat = (e_bar @ w_norm.transpose(-1, -2)).masked_fill(~strict, 0.0)
    a_inv = _neumann_inverse_lower_triangular(t_mat)
    y_aux = a_inv @ e_bar  # (B,H,Nc,C,Dk)
    rhs_known = z_c
    if symmetric:
        j_mat = (e_bar @ r_norm.transpose(-1, -2)).masked_fill(~strict, 0.0)
        rhs_known = rhs_known - j_mat @ z_c
    u_aux = a_inv @ rhs_known  # (B,H,Nc,C,Dv)
    a_qw = (q_g @ w_norm.transpose(-1, -2)).masked_fill(~tril, 0.0)
    a_qr = (
        (q_g @ r_norm.transpose(-1, -2)).masked_fill(~tril, 0.0) if symmetric else None
    )

    # Sequential pass over chunk-boundary states (fp32).
    state = _zeros_state(B, H, Dk, Dv, q, initial_state).float()
    s0_list, delta_list = [], []
    gs_last = gs[:, :, :, -1, :]  # (B,H,Nc,Dk)
    for n in range(Nc):
        # Chunk-local scaled initial state: S_hat0 = S0 * exp(ref_n)
        s0_hat = state * torch.exp(ref[:, :, n]).unsqueeze(-1)
        s0_list.append(s0_hat)
        delta_n = u_aux[:, :, n] - y_aux[:, :, n] @ s0_hat.to(compute_dtype)
        delta_list.append(delta_n)
        s_hat_new = s0_hat + w_norm[:, :, n].float().transpose(
            -1, -2
        ) @ delta_n.float()
        if symmetric:
            s_hat_new = s_hat_new + r_norm[:, :, n].float().transpose(
                -1, -2
            ) @ z_c[:, :, n].float()
        state = gs_last[:, :, n].unsqueeze(-1) * s_hat_new

    s0_stack = torch.stack(s0_list, dim=2)  # (B,H,Nc,Dk,Dv) fp32
    delta_stack = torch.stack(delta_list, dim=2)  # (B,H,Nc,C,Dv)
    out = q_g @ s0_stack.to(compute_dtype)
    out = out + a_qw @ delta_stack
    if symmetric:
        out = out + a_qr @ z_c

    out = out.reshape(B, H, Tpad, Dv)[:, :, :T, :]
    return out.to(q.dtype), state
