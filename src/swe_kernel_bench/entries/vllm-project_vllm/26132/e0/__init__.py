"""fp8_ds_mla MLA KV-cache write kernel (concat_and_cache_ds_mla_kernel).

BEFORE: one NoPE element per thread, 576-thread block, shared-memory staging of
per-warp partial max-abs values and per-tile scales with two __syncthreads().
AFTER: 8 NoPE elements (int4 vectorized load, 64-bit packed fp8 store) or 2 RoPE
elements per thread, 96-thread block, half-warp shuffle reduction, no shared memory.
"""
