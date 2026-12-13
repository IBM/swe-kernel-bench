"""NVFP4 2D (Linear) weight dequantization for W4A16 on SM<100.

A packed NVFP4 weight matrix ``[N, K/2]`` uint8 (two E2M1 nibbles per byte)
with per-block FP8-e4m3 scales and one FP32 per-tensor scale is expanded to a
dense ``[N, K]`` bf16 matrix on every forward step. The BEFORE is the
PyTorch-eager dequant already used elsewhere in the repository; the AFTER is a
dedicated 2D Triton kernel over a ``(cdiv(N, BLOCK_N), cdiv(K, BLOCK_K))`` grid.
"""
