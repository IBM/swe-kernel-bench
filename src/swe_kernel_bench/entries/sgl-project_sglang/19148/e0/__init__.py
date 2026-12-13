"""Fused FP8 quantize-and-store of the DeepSeek-V3.2 NSA indexer K cache.

BEFORE: two Triton kernel launches — per-token FP8 activation quantization
(``act_quant``) followed by a scatter-store of the FP8 bytes and the FP32 scale
into the paged ``index_k_with_scale`` buffer (``_set_k_and_s_triton``).

AFTER: a single CUDA kernel (one warp per token) that reduces the absmax,
computes the FP32 scale, quantizes/packs to FP8 E4M3 and writes the 128 key
bytes plus the 4-byte scale into the paged buffer in one pass.
"""
