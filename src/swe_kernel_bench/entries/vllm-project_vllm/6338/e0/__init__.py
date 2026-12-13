"""Advance-step input preparation for multi-step (speculative) decoding.

One update per decode query: write the sampled token into ``input_tokens``,
increment ``seq_lens``, set ``input_positions`` to the new last position, and
recompute ``slot_mapping`` from the paged-KV ``block_tables``.

source: host-side (CPU list/tensor construction + H2D copies) rebuild of the
decode input tensors.
target: a single CUDA kernel that updates all four tensors in place on GPU.
"""
