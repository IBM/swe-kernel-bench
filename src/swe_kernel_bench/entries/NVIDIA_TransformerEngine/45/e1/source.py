# Upstream legal notices.
# Copyright (c) 2022-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Reference RMSNorm backward."""

import torch


def source_impl(*, dz, x, rsigma, gamma):
    """Gradients of y = x * rsigma * gamma with respect to x and gamma.

    dz, x: (N, H); rsigma: (N,) float32; gamma: (H,).
    Returns (dx, dgamma) in the dtype of x and gamma respectively.
    """
    in_dtype = x.dtype
    w_dtype = gamma.dtype
    H = x.shape[-1]

    # Everything is accumulated in fp32.
    xf = x.float()
    dzf = dz.float()
    gf = gamma.float()
    rs = rsigma.float().unsqueeze(-1)

    y = xf * rs
    dy = gf.unsqueeze(0) * dzf

    # Weight grad: sum over rows of dz * y.
    dgamma = (dzf * y).sum(dim=0)

    # Input grad: rsigma * (dy - mean(dy * y) * y).
    mdyy = (dy * y).sum(dim=-1, keepdim=True) / H
    dx = rs * (dy - mdyy * y)

    return dx.to(in_dtype), dgamma.to(w_dtype)
