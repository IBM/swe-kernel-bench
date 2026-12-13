# Upstream legal notices.
# Copyright (c) 2022-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Reference RMSNorm forward."""

import torch

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float8_e4m3": torch.float8_e4m3fn,
}


def source_impl(*, x, gamma, eps, out_dtype, scale):
    """RMSNorm forward.

    Returns the normalized/scaled output in `out_dtype` and the per-row
    reciprocal root-mean-square in fp32. For an fp8 output type the output is
    additionally multiplied by `scale`, and the amax of the pre-scaling values
    plus the reciprocal of the scale are returned as well.
    """
    compute_dtype = torch.float32
    out_torch_dtype = _DTYPES[out_dtype]
    fp8_out = out_torch_dtype is torch.float8_e4m3fn

    xf = x.to(compute_dtype)

    # rsigma[i] = rsqrt(sum_j(x[i, j]^2) / H + eps)
    sq_mean = xf.pow(2).mean(dim=-1)
    rsigma = torch.rsqrt(sq_mean + eps)

    # tmp[i, j] = x[i, j] * rsigma[i] * gamma[j]
    tmp = xf * rsigma.unsqueeze(-1) * gamma.to(compute_dtype)

    if not fp8_out:
        return tmp.to(out_torch_dtype), rsigma

    amax = tmp.abs().amax().reshape(1)
    z = (tmp * scale).to(out_torch_dtype)
    scale_inv = torch.reciprocal(scale)
    return z, rsigma, amax, scale_inv
