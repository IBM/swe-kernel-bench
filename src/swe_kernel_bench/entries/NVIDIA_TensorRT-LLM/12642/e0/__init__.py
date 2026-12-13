"""Two-stage FlashDecoding paged decode attention (NVIDIA/TensorRT-LLM PR #12642).

Single-token-per-sequence decode attention over a combined HND paged KV cache of shape
[num_blocks, 2, n_kv_heads, page_size, head_dim].

source_impl: PyTorch reference -- gather the paged KV cache into dense
[B, n_kv_heads, seq_len, head_dim] tensors, repeat_interleave K/V for GQA and call
torch.nn.functional.scaled_dot_product_attention.

optimized_impl: the PR's Triton two-stage flash-decode pair -- a GQA head-batched,
page-aligned split-KV stage-1 kernel producing partial_o/partial_lse, plus an
LSE-weighted cross-split reduction in stage 2.
"""
