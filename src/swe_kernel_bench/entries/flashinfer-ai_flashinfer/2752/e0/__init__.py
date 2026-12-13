"""Top-p (nucleus) probability renormalization for FlashInfer sampling.

source.py: block-per-row ternary search over the vocabulary to locate the
top-p threshold, then renormalize.
target.py: AIR Top-P radix selection (11-bit passes / 2048 buckets, multiple
blocks per batch row) to locate the threshold, then renormalize.
"""
