"""Reduction-based Triton FP8 dynamic tensorwise conversion (float8nocompile).

Benchmarks the block-amax reduction FP8 conversion path: a per-block amax kernel
writing into a host-allocated `block_amaxes` buffer of size
`num_elements // BLOCK_SIZE`, a serial reduction kernel over that buffer to get
the global amax and scale, and an elementwise conversion kernel.
"""
