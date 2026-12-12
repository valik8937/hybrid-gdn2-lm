from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 49152
    d_model: int = 512
    n_layer: int = 28
    n_head: int = 8
    n_kv_head: int = 2
    intermediate_size: int = 1408
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    softmax_every: int = 4  # every 4th layer uses softmax attention (3:1 hybrid)
    linear_variant: str = "kda_plus"  # "kda_plus" (stabilized) | "gdn2" | "gdn"
    gate_rank: int = 64  # low-rank trunk for erase/write/decay gate projections
    gdn_chunk_size: int = 64
    gdn_checkpoint_chunks: bool = True  # recompute chunks in backward (T4 memory)
    core_impl: str = "auto"  # "auto" (FLA Triton if avail.) | "pytorch" | "fla"
    core_dtype: str = "auto"  # "auto" | "fp32" | "fp16" for delta-core GEMMs
    gdn_solver: str = "neumann"  # "neumann" (matmul only) | "triangular"
    decay_log_min: float = -2.0  # lower bound on per-step log-decay (stability)
    conv_kernel: int = 4  # short causal depthwise conv in GDN layers (0 = off)
    grad_checkpoint: bool = False

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_head == 0
        return self.d_model // self.n_head
