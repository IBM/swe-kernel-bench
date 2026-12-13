"""Qwen2-VL multimodal rotary positional embedding (M-RoPE).

BEFORE: the HuggingFace eager PyTorch reference `apply_multimodal_rotary_pos_emb`,
which materializes per-section-gathered cos/sin via split/cat and then computes
`q * cos + rotate_half(q) * sin` for q and k.

AFTER: a single fused Triton kernel that gathers the temporal/height/width cos/sin
sections directly from the (3, 1, seq_len, head_dim) tables and applies the
rotate-half multiply in place on q and k, wrapped in an autograd.Function whose
backward re-launches the same kernel with BACKWARD_PASS=True.

Both sides run forward followed by torch.autograd.grad and return
(q_out, k_out, q_grad, k_grad), matching the "full" mode of the PR's benchmark.
"""
