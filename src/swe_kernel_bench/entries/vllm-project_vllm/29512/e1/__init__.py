"""Vectorized 128-bit loads for the interleaved SwiGLU-OAI gated activation CUDA kernel.

`swigluoai_and_mul` consumes an interleaved `[gate0, up0, gate1, up1, ...]` tensor of
shape `[..., 2 * d]` and produces `[..., d]`. The scalar baseline issues two strided
`__ldg` loads and one scalar store per output element; the optimized version issues one
128-bit `int4` load covering `VEC_SIZE / 2` gate/up pairs and one 64-bit `int2` store.
"""
