"""Hybrid GPT assembly: alternating GDN / softmax-attention blocks."""

import torch
import torch.nn as nn

from .attention import GatedDeltaAttention, SoftmaxAttention
from .config import GPTConfig
from .feedforward import SwiGLU
from .losses import chunked_linear_cross_entropy
from .norms import RMSNorm


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.use_softmax = (
            cfg.softmax_every > 0 and (layer_idx + 1) % cfg.softmax_every == 0
        )
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mixer = (
            SoftmaxAttention(cfg) if self.use_softmax else GatedDeltaAttention(cfg)
        )
        self.mlp = SwiGLU(cfg)

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied embeddings
        self.apply(self._init_weights)
        # _init_weights zeroes all biases; restore scalar-GDN gate-bias inits
        # (channel-wise variants keep their dt_bias/A_log parameters as-is).
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, GatedDeltaAttention) and m.alpha_proj is not None:
                    m.alpha_proj.bias.fill_(2.0)
                    m.beta_proj.bias.fill_(0.0)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.max_seq_len, (
            f"sequence length {T} exceeds max_seq_len {self.cfg.max_seq_len}"
        )
        x = self.tok_emb(idx)
        for block in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.final_norm(x)
        if targets is not None:
            # Chunked CE: never materializes (tokens x vocab) logits, which
            # OOMs on 16GB T4 at seq=2048. Returns logits=None in this path.
            loss = chunked_linear_cross_entropy(
                x, self.lm_head.weight, targets, chunk_tokens=1024
            )
            return None, loss
        logits = self.lm_head(x)
        return logits, None

    def num_params(self) -> int:
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        return total
