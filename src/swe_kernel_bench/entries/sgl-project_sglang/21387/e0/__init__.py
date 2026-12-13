"""Diffusion interleaved rotary embedding (RoPE) Triton kernel.

Compares a one-program-per-(token, head) Triton rotary kernel against a variant
that processes a BLOCK_HEADS x BLOCK_HS_HALF tile of heads per token in a single
program over a 2D grid, reusing the cos/sin row across the head axis.
"""
