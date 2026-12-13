"""Fused FP8 transpose + bias-gradient (dbias) benchmark entry.

Derived from NVIDIA/TransformerEngine PR #73, which added a fused FP8
transpose + column-sum kernel (``nvte_fp8_transpose_dbias``). The BEFORE
path is the pre-existing hand-written ``nvte_transpose`` kernel followed by
a separate reduction of the same FP8 input along its first dimension; the
AFTER path produces both results in a single pass over the input.
"""
