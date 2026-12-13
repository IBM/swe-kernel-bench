"""AWQ 4-bit weight dequantization: PyTorch reference vs 2D-tiled Triton kernel.

Extracted from vllm-project/vllm PR #7386, which adds a Triton implementation of
``awq_dequantize`` that unpacks an int32 ``[K, M // 8]`` AWQ qweight tensor into a
dense ``[K, M]`` half-precision tensor.
"""
