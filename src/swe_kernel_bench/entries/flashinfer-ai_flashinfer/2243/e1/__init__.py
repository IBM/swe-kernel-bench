"""flashinfer PR #2243: fused add + RMSNorm + FP8 (e4m3) quantization in one CUDA kernel.

The baseline runs the pre-PR fused add + RMSNorm CUDA kernel and then a separate
scale/clamp/cast-to-FP8 pass; the optimized path performs both in a single kernel.
"""
