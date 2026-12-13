"""Triton paged context/prefill attention over a combined HND paged KV cache.

Extracted from NVIDIA/TensorRT-LLM PR #12642, which adds a Triton paged attention
backend for AutoDeploy. This entry covers the autotuned causal context/prefill
kernel (`_paged_context_kernel`) and its launcher, benchmarked against the PyTorch
`scaled_dot_product_attention` reference the PR validates it with.
"""
