"""Fused SiLU-and-mul + per-(token, group) FP8/INT8 block quantization CUDA kernel.

BEFORE: one thread block per (token, group), scalar loads/stores, shared-memory
log2(group_size) tree reduction for the per-group abs-max.
AFTER: one warp per (token, group) with vectorized loads/stores and a
__shfl_xor_sync butterfly reduction.
"""
