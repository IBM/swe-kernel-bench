"""cp_gather_cache: gather paged MLA KV-cache blocks into a contiguous buffer.

Baseline: per-batch PyTorch block indexing of the paged cache (whole blocks plus
partial-block slices at the sequence start/end) concatenated with ``torch.cat``.
Optimized: a single CUDA kernel that copies cache entries token-wise, splitting each
sequence over ``gridDim.y`` and tracking a per-token block/offset pair so the starting
slot need not be block aligned.
"""
