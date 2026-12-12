"""Model assembly: hybrid pattern, all linear variants, shapes, param count."""

import torch

from hybridlm import GPT, GPTConfig
from hybridlm.attention import GatedDeltaAttention, SoftmaxAttention


def tiny_config(variant="kda_plus", core_impl="auto"):
    return GPTConfig(
        vocab_size=1000,
        d_model=64,
        n_layer=4,  # G G G S with softmax_every=4
        n_head=4,
        n_kv_head=2,
        intermediate_size=128,
        max_seq_len=128,
        gdn_chunk_size=16,
        linear_variant=variant,
        core_impl=core_impl,
    )


def test_all_linear_variants_step():
    for variant in ("gdn", "gdn2", "kda_plus"):
        torch.manual_seed(0)
        cfg = tiny_config(variant)
        model = GPT(cfg)
        n_delta = sum(isinstance(b.mixer, GatedDeltaAttention) for b in model.blocks)
        n_soft = sum(isinstance(b.mixer, SoftmaxAttention) for b in model.blocks)
        assert (n_delta, n_soft) == (3, 1), (variant, n_delta, n_soft)

        idx = torch.randint(0, cfg.vocab_size, (2, 37))
        logits, loss = model(idx, idx)
        assert logits is None  # chunked CE path does not materialize logits
        assert torch.isfinite(loss)
        logits_only, no_loss = model(idx)
        assert logits_only.shape == (2, 37, cfg.vocab_size) and no_loss is None
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        print(f"OK variant={variant} forward/backward loss={loss.item():.3f}")


def test_fla_impl_fallback_on_cpu():
    # No CUDA here: core_impl="fla" must fall back to the batched PyTorch
    # core instead of crashing (FLA kernels are CUDA-only).
    torch.manual_seed(0)
    cfg = tiny_config(variant="gdn2", core_impl="fla")
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 37))
    _, loss = model(idx, idx)
    loss.backward()
    assert torch.isfinite(loss)
    print("OK core_impl=fla falls back cleanly without CUDA/FLA")


def test_default_config_param_count():
    cfg = GPTConfig()
    model = GPT(cfg)
    n = model.num_params()
    print(f"default config params: {n / 1e6:.1f}M")
    assert 115_000_000 < n < 127_000_000, n
    print("OK default config is ~121M params")
