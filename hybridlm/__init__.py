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
  training          training loop (used by root train.py CLI)
"""

from .config import GPTConfig
from .model import GPT

__all__ = ["GPT", "GPTConfig"]
