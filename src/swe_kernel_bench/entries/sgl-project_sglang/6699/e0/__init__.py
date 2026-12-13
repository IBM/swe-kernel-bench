"""EP MoE pre-reorder scatter: Triton baseline vs. CUDA kernel.

Extracted from sgl-project/sglang PR #6699, which replaces the hand-written
Triton `pre_reorder_triton_kernel` with a CUDA `ep_pre_reorder_cuda_kernel`
that uses 16-byte vectorized loads/stores.
"""
