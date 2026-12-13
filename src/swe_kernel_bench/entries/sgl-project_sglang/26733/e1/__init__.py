"""Grouped gated RMSNorm for Mamba2 (n_groups > 1).

Computes ``group_rms_norm(x * silu(gate)) * weight`` over ``hidden // group_size``
independent groups along the last dimension.

BEFORE: an eager PyTorch chain of separate elementwise/reduction ops.
AFTER:  a single fused Triton kernel with one program per (row-block, group).
"""
