"""Hybrid GDN/softmax language model package.

Modules:
  config            GPTConfig dataclass (single source of model shape)
  norms             RMSNorm
  rope              rotary position embeddings helpers
  linear_attention  Gated DeltaNet core (chunkwise + recurrent reference)
  attention         token mixers: SoftmaxAttention (GQA), GatedDeltaAttention
  feedforward       SwiGLU MLP
  model             Block + GPT assembly
  data              tokenization helpers + packed-bin batch sampling
  checkpoint        atomic save/load of training checkpoints
  optim               Muon (2D matrices) + AdamW (rest), AdamW fallback
  losses              chunked linear cross-entropy (no full logits)
  memory              GPU allocated/reserved/peak + host RSS reporting
  kernels/            optional fused Triton backends (FLA GDN-2)
  training            training loop (used by root train.py CLI)
"""

from .config import GPTConfig
from .model import GPT

__all__ = ["GPT", "GPTConfig"]
