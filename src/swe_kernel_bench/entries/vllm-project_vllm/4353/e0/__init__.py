"""Scatter per-token key/value tensors into a paged NHD-layout KV cache.

Writes ``key``/``value`` of shape ``[num_tokens, num_heads, head_size]`` into
paged caches of shape ``[num_blocks, block_size, num_heads, head_size]`` using a
``slot_mapping`` of flat slot indices, skipping negative (padded) slots.
"""
