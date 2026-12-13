"""Append ragged MLA (compressed-KV + K-PE) rows into a paged MLA KV cache.

BEFORE: PyTorch index-copy scatter over the flattened caches.
AFTER:  vectorized CUDA scatter kernel (AppendPagedKVMlaCacheKernel).
"""
