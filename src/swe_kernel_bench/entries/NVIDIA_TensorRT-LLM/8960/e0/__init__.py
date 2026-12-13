"""DeepSeek-V3.2 sparse-attention indexer K-cache scatter.

Scatters FP8-quantized K bytes plus one float32 per-token scale into a paged,
possibly non-contiguous indexer K-cache pool addressed by flat byte indices.
"""
