"""Jagged (per-group) rowwise fp8 scaling Triton kernel for the row-major left
operand of `grad_B = grad_output_t @ input` in MoE fp8 training.

BEFORE: `_triton_fp8_row_major_jagged_rowwise_scales` autotuned over
(BLOCK_SIZE_ROWS, BLOCK_SIZE_COLS) in {128, 256}^2, keyed on `num_elements`,
requiring a contiguous input.

AFTER: the same kernel re-parameterized to (BLOCK_SIZE in {1,16,32,64},
BLOCK_SIZE_ITER in {32,64,128,256}) with num_warps in {1,4} and num_stages in
{2,3}, keyed on `M`, with the contiguity precondition dropped. The much smaller
row block raises grid occupancy (NCU reported "grid too small" for the BEFORE).
"""
