"""Batch-invariant batched matrix multiply (BMM) for vLLM's deterministic path.

BEFORE: `bmm_batch_invariant` looped over the batch dimension in Python, calling
the persistent 2D Triton GEMM (`matmul_persistent`) once per batch element and
combining the per-slice results with `torch.stack`.

AFTER: a single batched Triton GEMM kernel (`bmm_kernel`) computes
(B, M, K) x (B, K, N) -> (B, M, N) in one launch, using a 2D grid of
(B, num_m_tiles * num_n_tiles) with batch offsets applied through
stride_ab/stride_bb/stride_cb and a fixed-order fp32 K accumulation loop that
keeps the result batch invariant.
"""
