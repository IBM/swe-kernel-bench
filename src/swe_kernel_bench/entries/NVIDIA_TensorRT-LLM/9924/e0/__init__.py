"""Helix (context-parallel attention) post-processing for the cp_dim=2 layout.

Combines per-cp-rank partial attention outputs
gathered_o [num_tokens, num_heads, cp_size, kv_lora_rank] with their
log-sum-exp statistics gathered_stats [num_tokens, num_heads, cp_size, 2]
into output [num_tokens, num_heads * kv_lora_rank], scaled by `scale`.
"""
