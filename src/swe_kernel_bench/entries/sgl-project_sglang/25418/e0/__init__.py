"""DeepSeek-V4 paged KV-cache dequantization benchmark entry.

Compares a pure-PyTorch vectorized-indexing reference that decodes the
DeepSeek-V4 paged quantized KV-cache byte layout against a Triton kernel that
gathers and dequantizes one token per program into a bf16 workspace row.
"""
