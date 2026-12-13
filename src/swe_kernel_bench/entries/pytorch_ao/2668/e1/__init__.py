"""Jagged colwise fp8 scaling Triton kernel: autotune re-parameterization.

Per-group (jagged) colwise amax/scale computation and float8 conversion for the
column-major right operand of ``grad_B = grad_output_t @ input`` in MoE training.
BEFORE uses large 2D (BLOCK_SIZE_ROWS x BLOCK_SIZE_COLS) tiles over {128, 256}
with an autotune key on ``num_elements`` and requires a column-major input;
AFTER re-parameterizes to (BLOCK_SIZE, BLOCK_SIZE_ITER) with much smaller
BLOCK_SIZE to expose more program instances, keys on ``K``, accepts a
row-major input directly, and forces a column-major output buffer.
"""
