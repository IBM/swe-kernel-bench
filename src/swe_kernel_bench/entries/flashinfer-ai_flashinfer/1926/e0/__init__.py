"""LayerNorm for mixed dtypes: bfloat16 input/output with float32 gamma/beta.

BEFORE: upcast the bf16 input to fp32, call torch's layer_norm with the fp32
affine parameters, cast the result back to bf16.

AFTER: a single fused CUDA kernel, one block per token, that block-reduces the
mean, block-reduces the variance, then normalizes/scales/shifts, caching the
row in dynamic shared memory and processing it as bfloat162 pairs.
"""
