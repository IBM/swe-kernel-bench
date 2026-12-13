"""FP8 blockwise (128x1) activation quantization for the GEMM RHS operand.

Compares a per-column Triton quantization kernel that loads skinny
(BLOCK_SIZE x 1) strips against one that loads 2D (BLOCK_SIZE x NUM_GROUPS)
chunks to obtain coalesced global memory accesses.
"""
