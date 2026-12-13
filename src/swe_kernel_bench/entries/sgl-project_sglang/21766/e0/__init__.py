"""Fused gated activation (act_and_mul): out[t, i] = act(input[t, i]) * input[t, i + hidden].

source: the AOT sgl-kernel / FlashInfer-derived ``act_and_mul_kernel`` (one block per token,
16-byte vectorized loads cast to fp32, no PDL).
target: the JIT ``act_and_mul_kernel`` introduced by sglang PR #21766 (flat one-thread-per-vector
mapping, AlignedVector load/store and Programmatic Dependent Launch).
"""
