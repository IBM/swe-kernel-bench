"""LTX2 split rotary embedding Triton kernel: one program per (token, head) vs 2D head-tiled program.

The kernel applies split (half-rotate) rotary position embeddings to a packed
[batch, seq_len, num_heads * head_dim] BF16 activation tensor using per-head
cos/sin tables of shape [batch, num_heads, seq_len, head_dim // 2].
"""
