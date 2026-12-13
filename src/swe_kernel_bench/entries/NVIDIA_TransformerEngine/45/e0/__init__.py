"""RMSNorm forward benchmark entry (NVIDIA/TransformerEngine PR #45).

BEFORE: high-level reference implementation of the RMSNorm forward math
(y = x * rsqrt(mean(x^2) + eps) * gamma, plus the per-row rsigma), matching the
CPU reference the PR adds alongside its kernel.

AFTER: the fused RMSNorm forward CUDA kernels the PR introduces
(rmsnorm_fwd_tuned_kernel / rmsnorm_fwd_general_kernel) with their launchers and
hidden-size/batch-size dispatch.
"""
