"""Renormalize MoE routing: per-token top-K over router logits followed by softmax
over the selected scores, producing (topk_indices, topk_values)."""
