"""Per-token dynamic FP8 quantization CUDA kernel (sgl-kernel `sgl_per_token_quant_fp8`).

BEFORE (source.py): the vectorized `per_token_quant_fp8_kernel` with
`vec_size = 16 / sizeof(T)` and a scalar per-element store loop into the fp8 output.

AFTER (target.py): the same kernel with a fixed `VEC_SIZE = 16` (128-bit fp8 store
granularity) and a single `uint4` (128-bit) vectorized store of the 16 quantized
fp8 values.
"""
