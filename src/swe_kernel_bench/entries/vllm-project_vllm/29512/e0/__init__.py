"""Gated-activation (`silu_and_mul` family) CUDA kernel benchmark entry.

Compares vLLM's scalar grid-stride `act_and_mul_kernel` against the 128-bit
(`int4`) vectorized version of the same kernel template.
"""
