"""FLA (flash-linear-attention) Triton backend for GDN-2.

Uses FLA's fused chunk_gdn2 kernels (Triton, with hand-written backward)
when the `fla` package is importable. Any failure (package missing,
kernel compile error on the installed GPU/triton combo, etc.) disables
the backend for the rest of the process and returns None so the caller
falls back to the batched pure-PyTorch WY implementation.

Install on Kaggle (uses the image's own torch/triton):
    pip install --no-deps fla-core
"""

import torch

_state = {"available": None, "disabled": False, "warned": False}


def fla_gdn2_available():
    if _state["available"] is None:
        try:
            from fla.ops.gdn2 import chunk_gdn2  # noqa: F401

            _state["available"] = True
        except Exception:
            _state["available"] = False
    return _state["available"] and not _state["disabled"]


def try_gdn2_fla(q, k, v, log_decay, erase, write, scale):
    """Run FLA chunk_gdn2 on (B, T, H, D) tensors; None on any failure.

    q must be L2-normalized and *unscaled* (scale is applied by the kernel).
    log_decay is per-token log-decay g (<= 0), erase/write gates in [0, 1].
    """
    if _state["disabled"] or not fla_gdn2_available():
        return None
    try:
        from fla.ops.gdn2 import chunk_gdn2

        out, _final_state = chunk_gdn2(
            q,
            k,
            v,
            log_decay,
            erase,
            write,
            scale=scale,
            output_final_state=False,
        )
        return out
    except Exception as e:  # compile error, unsupported arch, OOM, ...
        _state["disabled"] = True
        if not _state["warned"]:
            _state["warned"] = True
            print(
                f"WARNING: FLA GDN-2 kernel failed ({type(e).__name__}: {e}); "
                "falling back to batched PyTorch core for this process",
                flush=True,
            )
        return None
