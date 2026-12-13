"""Store key/value rows into a paged KV cache at scattered row indices.

BEFORE: PyTorch advanced-indexing scatter (`k_cache[indices] = k`), including the
two-CUDA-stream variant used during CUDA-graph capture.

AFTER: a single CUDA kernel that assigns one warp per row slice and copies both the K
and the V row with vectorized (up to 128-bit) warp-wide loads/stores, splitting wide
rows across 2 or 4 warps and launching with programmatic dependent launch where the
architecture supports it.
"""
