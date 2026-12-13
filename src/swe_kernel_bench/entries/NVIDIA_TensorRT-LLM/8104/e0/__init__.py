"""Helix (ring-attention) output merge for MLA.

BEFORE: the multi-op eager PyTorch reference that computes the log-sum-exp
correction factors and the corrected weighted sum over the CP ranks.

AFTER: a single fused CUDA kernel (`helix_postprocess_kernel`) that computes the
correction factors in warp 0 while the remaining warps prefetch 16-byte chunks of
the gathered outputs, accumulating the corrected sum in fp32.
"""
