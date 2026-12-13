"""int8 x int2 (2-bit packed) matrix multiplication benchmark entry.

BEFORE: unpack the 2-bit packed weight matrix into a full int32 matrix, then run a
dense float32 ``torch.matmul``.
AFTER: a Triton tiled/grouped GEMM that unpacks the 2-bit fields on the fly inside
the K-loop and accumulates with ``tl.dot(..., out_dtype=tl.int32)``.
"""
