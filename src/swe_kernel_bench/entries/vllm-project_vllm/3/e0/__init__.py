"""vLLM PR #3: fused single-query cached KV attention (paged decode attention).

BEFORE: a per-token PyTorch loop that gathers keys/values out of the paged KV
cache block by block and runs an einsum/softmax/einsum reference attention.
AFTER: a single CUDA kernel that reads K/V directly from the cache via the
block tables and computes QK, softmax and the V-weighted sum on the GPU.
"""
