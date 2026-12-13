"""Fused int8/fp8 scaled matrix multiply (symmetric per-token / per-channel dequant).

BEFORE: unfused PyTorch upcast -> torch.mm in float32 -> apply row/column scales
-> cast to out_dtype -> add bias.
AFTER: a single Triton GEMM that accumulates in int32/fp32 and applies both
dequant scales and the bias inside the kernel epilogue.
"""
