"""Fused dual jagged colwise FP8 quantization kernel for the MoE backward pass.

BEFORE: two sequential launches of the per-group colwise FP8 scale-and-cast
Triton kernel (one for padded_grad_output, one for padded_A).
AFTER: a single launch of a dual kernel that merges the per-group row-iteration
loops of both tensors in each of its two passes.
"""
