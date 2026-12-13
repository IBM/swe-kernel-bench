"""cupyx.scipy.special.exprel: fused elementwise CUDA ufunc for (exp(x) - 1) / x.

Extracted from cupy/cupy PR #7474, which adds `exprel` as a single
`_core.create_ufunc` elementwise kernel. The baseline is `scipy.special.exprel`,
the host reference the PR benchmarks and tests against.
"""
