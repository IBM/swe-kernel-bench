"""Unpacking of tensor-core-tiled int4 packed weights back to the N x K int32 logical layout.

Compares a PyTorch/ATen gather-based inversion of the ``_convert_weight_to_int4pack``
tensor-core tiling against a custom CUDA warp-per-supertile unpack kernel.
"""
