"""RMSNorm + per-tensor FP8 (e4m3) quantization fusion.

BEFORE: hand-written CUDA RMSNorm kernel writing an FP16/BF16 tensor, followed by a
separate scale + clamp + cast-to-FP8 step.
AFTER: a single CUDA kernel that normalizes, applies the weight, multiplies by 1/scale,
clamps to the e4m3 range and cast_stores straight into the FP8 output tensor.
"""
