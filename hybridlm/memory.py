"""Memory reporting for training logs: GPU allocated/reserved/peak + host RSS.

GPU numbers come from the PyTorch caching allocator:
  * memory_allocated      — bytes currently occupied by tensors (what OOM cares about)
  * memory_reserved       — bytes the allocator has grabbed from the driver
                            (this is what nvidia-smi roughly shows, plus CUDA context)
  * max_memory_allocated  — peak allocated since reset_peak_memory_stats()
Host RSS is the current resident set of this process (psutil if available,
else /proc/self/status VmRSS).
"""

import torch


def _gib(n_bytes):
    return n_bytes / 1024**3


def host_rss_bytes():
    try:
        import psutil

        return psutil.Process().memory_info().rss
    except Exception:
        pass
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024  # kB -> bytes
    except Exception:
        pass
    return 0


def reset_peak_stats(device):
    if device is not None and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def format_memory(device):
    parts = []
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        parts.append(
            f"gpu alloc {_gib(torch.cuda.memory_allocated(device)):.2f}G "
            f"res {_gib(torch.cuda.memory_reserved(device)):.2f}G "
            f"peak {_gib(torch.cuda.max_memory_allocated(device)):.2f}G"
        )
    rss = host_rss_bytes()
    if rss:
        parts.append(f"host RSS {_gib(rss):.2f}G")
    return " | ".join(parts) if parts else "mem n/a"
