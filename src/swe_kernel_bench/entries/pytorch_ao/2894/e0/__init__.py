"""Blocked/swizzled (cuBLAS Tmem) layout conversion for 3D mxfp8 expert weight scales.

Converts an (E, N, K // block_size) tensor of 8-bit (E8M0 / uint8) mxfp8 scales into
the cuBLAS block-scaled swizzle layout, one flattened blocked buffer per expert group.
"""
