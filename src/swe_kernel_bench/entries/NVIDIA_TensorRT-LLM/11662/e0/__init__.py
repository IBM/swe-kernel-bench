"""FP8 (e4m3) per-tensor quantization of a bf16 matrix.

Compares the scalar element-at-a-time CUDA quantization kernel against a
vectorized variant using 128-bit loads and 64-bit stores.
"""
