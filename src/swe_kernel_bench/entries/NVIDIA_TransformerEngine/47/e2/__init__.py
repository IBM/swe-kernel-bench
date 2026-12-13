"""FP8 GeGLU backward with cast + transpose outputs.

Computes the gated-GELU gradient for a [N, 2H] pre-activation input and a
[N, H] incoming gradient, scales the result into an FP8 output, and produces
both the row-major [N, 2H] cast output and the [2H, N] transposed output
together with the amax of the unscaled values.
"""
