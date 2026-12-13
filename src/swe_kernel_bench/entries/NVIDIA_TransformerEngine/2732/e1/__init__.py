"""Column-wise MXFP8 scale_inv unswizzle: GEMM-interleaved layout back to compact column-major.

Converts a column-wise MXFP8 scaling-factor tensor from the interleaved layout that the
GEMM consumes back into the compact column-major layout, using 128x4 scaling-factor tiles.
"""
