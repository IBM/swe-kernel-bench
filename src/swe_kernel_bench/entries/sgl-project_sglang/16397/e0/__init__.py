"""Fused gated (RMS/Layer)Norm forward Triton kernel from sglang's FLA layers.

BEFORE: one Triton program per row (1D `BLOCK_N` tile, grid `(M, ngroups)`).
AFTER:  one program per 2D tile of `ROWS_PER_BLOCK` x `BLOCK_N`, with the row
count derived from the device SM count.
"""
