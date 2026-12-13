"""Fused silu-mul + per-token-group FP8 (e4m3) quantization with column-major scales.

Reads a bf16 [M, N] gate-up activation tensor, computes silu(x[:, :N/2]) * x[:, N/2:],
and quantizes the result in groups of 128 along the last dimension, producing an
[M, N/2] float8_e4m3fn tensor plus an [M, (N/2)/128] fp32 column-major scale tensor.
"""
