"""Gated RMSNorm / LayerNorm forward Triton kernel from vllm-project/vllm PR #26207.

Compares the one-row-per-program Triton forward kernel (`layer_norm_fwd_kernel`) against
the 2D-tiled rewrite that processes `ROWS_PER_BLOCK` rows per program.
"""
