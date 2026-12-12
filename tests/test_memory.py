"""Memory reporting helpers on CPU (no CUDA tensors)."""

import torch

from hybridlm.memory import format_memory, host_rss_bytes, reset_peak_stats


def test_memory_helpers_cpu():
    rss = host_rss_bytes()
    assert rss > 0
    reset_peak_stats(torch.device("cpu"))  # must be a no-op, not crash
    s = format_memory(torch.device("cpu"))
    assert "host RSS" in s, s
    print(f"OK memory helpers: host RSS {rss / 2**30:.2f}G; log fragment: {s}")
