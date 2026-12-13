"""MoE unpermute-and-reduce: gather the expanded grouped-GEMM output back to one
row per token, scaling each of the topk contributions by its routing weight.

BEFORE: the PyTorch unpermute+reduce path (inverse-permutation gather, in-place
weight multiply, then the `moe_sum` topk reduction).
AFTER:  a fused CUDA `finalizeMoeRouting` kernel that does the whole thing with
one block per original token, 128-bit vectorized loads and float accumulation.
"""
