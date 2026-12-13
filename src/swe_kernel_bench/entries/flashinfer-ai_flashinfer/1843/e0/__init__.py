"""Warp-level persistent QK RMSNorm over a 3D tensor [batch_size, num_heads, head_dim].

BEFORE: one CTA per row vectorized RMSNorm kernel with a shared-memory cross-warp
reduction, driven through a 2D (batch_size * num_heads, head_dim) view.
AFTER: a persistent kernel where one warp owns a whole (batch, head) row, reducing
with warp shuffles only and indexing the input/output with independent batch/head
strides so non-contiguous head dimensions need no repacking.
"""
