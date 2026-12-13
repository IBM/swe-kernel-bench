"""mHC post mapping (HC=4, bf16) benchmark entry.

Computes ``out[..., new_hc, h] = x[..., h] * post_layer_mix[..., new_hc]
+ sum_old residual[..., old_hc, h] * comb_res_mix[..., old_hc, new_hc]``.

source_impl: PyTorch broadcast-multiply plus an einsum contraction.
optimized_impl: fused bf16 HC=4 CUDA kernels (vectorized 128-bit loads/stores,
warp-broadcast mix coefficients, token-vec / split / persistent-split plans,
scalar fallback for non-vec-aligned hidden sizes).
"""
