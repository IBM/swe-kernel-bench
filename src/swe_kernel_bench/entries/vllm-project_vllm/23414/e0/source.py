# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

import torch


def _norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def source_impl(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Polynomial normalization.

    Computes x -> w_0 * RMSNorm(x^3) + w_1 * RMSNorm(x^2) + w_2 * RMSNorm(x) + b
    where w_n is the learned weight and b is the bias.
    """
    orig_dtype = x.dtype
    x_float = x.to(torch.float32)
    output = (weight[0] * _norm(x_float**3, eps) +
              weight[1] * _norm(x_float**2, eps) +
              weight[2] * _norm(x_float, eps) + bias)
    return output.to(orig_dtype)
