"""Fused single-pass categorical sampling from a probability matrix.

flashinfer PR #207 adds `SamplingFromProbKernel` / `SamplingFromProb`
(include/flashinfer/sampling.cuh): one block per row streams `probs` with
16-byte vectorized loads, builds a running inclusive CDF with a cub
`BlockScan<BLOCK_SCAN_RAKING_MEMOIZE>`, locates the first index whose CDF
exceeds the uniform sample `u` via `BlockAdjacentDifference::SubtractLeft`, and
breaks out of the tile loop as soon as the running aggregate exceeds `u` — so
the full CDF is never materialized.

The BEFORE is the unfused multi-pass formulation this replaces: a full
cumulative sum over `probs` followed by a searchsorted against `u`.
"""
