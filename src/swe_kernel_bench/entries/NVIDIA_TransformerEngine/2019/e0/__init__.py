"""Batched MXFP8 scaling-factor swizzle for grouped GEMM (NVIDIA/TransformerEngine PR #2019).

Baseline: one `swizzle_row_scaling_kernel`/`swizzle_col_scaling_kernel` launch per GEMM
operand. Optimized: a single `multi_tensor_swizzle_*_scaling_kernel` launch that handles all
operands via a packed argument struct, a block-range prefix sum and an emulated 2D grid.
"""
