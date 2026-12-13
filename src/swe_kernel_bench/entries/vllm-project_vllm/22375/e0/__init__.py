"""Qwen2-VL / Qwen2.5-VL multimodal rotary embedding (mrope) forward pass.

Applies neox-style rotary position embeddings to flattened query and key
activations, where the cos/sin values for each token are selected from three
positional axes (temporal / height / width) according to a per-axis section
split of the head dimension.
"""
