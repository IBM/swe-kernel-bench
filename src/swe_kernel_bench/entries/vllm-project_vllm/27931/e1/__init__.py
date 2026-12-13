"""vLLM PR #27931: vectorized loads in the fused RMSNorm + static FP8 quant kernel.

`source.py` holds the pre-PR `rms_norm_static_fp8_quant_kernel`, whose normalize +
quantize loop re-read `input[...]` and `weight[idx]` one scalar at a time behind a
fixed 1024-thread block. `target.py` holds the post-PR kernel, templated on
`VEC_SIZE`, which loads input and weight through `vec_n_t<scalar_t, VEC_SIZE>` packs
and sizes its block from `gcd(16 / sizeof(scalar_t), hidden_size)`.
"""
