"""NVFP4 quantize-dequantize emulation for 2D activations.

BEFORE: eager-PyTorch reference chain (per-group amax -> fp8-e4m3 block scale ->
threshold rounding to E2M1 -> rescale), each step a separate HBM round trip.
AFTER: a single fused Triton kernel over a 2D (rows x tiles of groups) grid.
"""
