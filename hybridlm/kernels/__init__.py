"""Optional fused Triton kernel backends for the delta-rule core.

The pure-PyTorch batched implementation in linear_attention.py is the
portable fallback. When flash-linear-attention (FLA) is installed and a
CUDA device is present, the GDN-2 variant can run through FLA's fused
Triton kernels (fla.ops.gdn2) instead — see fla_backend.py.
"""
