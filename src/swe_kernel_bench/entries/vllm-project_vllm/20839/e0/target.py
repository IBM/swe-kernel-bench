# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao.
#
# Upstream attribution: state-spaces/mamba.
#
# End upstream legal notices.

"""Fused gated RMSNorm Triton kernel (RMSNorm after SiLU gate, one group, no bias)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _layer_norm_fwd_1pass_kernel(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    Z,  # pointer to the other branch
    Rstd,  # pointer to the 1/std
    stride_x_row: tl.int64,
    stride_y_row: tl.int64,
    stride_z_row: tl.int64,
    M: tl.int64,  # number of rows in X
    N: tl.int64,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_N: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    row = tl.program_id(0)
    X += row * stride_x_row
    Y += row * stride_y_row
    Z += row * stride_z_row
    # Compute variance
    cols = tl.arange(0, BLOCK_N)
    x = tl.load(X + cols, mask=cols < N, other=0.).to(tl.float32)
    z = tl.load(Z + cols, mask=cols < N).to(tl.float32)
    x *= z * tl.sigmoid(z)
    xbar = tl.where(cols < N, x, 0.)
    var = tl.sum(xbar * xbar, axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)
    tl.store(Rstd + row, rstd)
    # Normalize and apply linear transformation
    mask = cols < N
    w = tl.load(W + cols, mask=mask).to(tl.float32)
    x_hat = x * rstd
    y = x_hat * w
    # Write output
    tl.store(Y + cols, y, mask=mask)


def _layer_norm_fwd(x, weight, eps, z, out=None):
    M, N = x.shape
    assert x.stride(-1) == 1
    assert z.stride(-1) == 1
    assert z.shape == (M, N)
    assert weight.shape == (N, )
    assert weight.stride(-1) == 1
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    rstd = torch.empty((M, ), dtype=torch.float32, device=x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
    if N > BLOCK_N:
        raise RuntimeError(
            "This layer norm doesn't support feature dim >= 64KB.")
    # heuristics for number of warps
    num_warps = min(max(BLOCK_N // 256, 1), 8)
    grid = (M, )
    with torch.cuda.device(x.device.index):
        _layer_norm_fwd_1pass_kernel[grid](x,
                                           out,
                                           weight,
                                           z,
                                           rstd,
                                           x.stride(0),
                                           out.stride(0),
                                           z.stride(0),
                                           M,
                                           N,
                                           eps,
                                           BLOCK_N=BLOCK_N,
                                           num_warps=num_warps)
    return out, rstd


def rms_norm_gated(x, weight, z, eps=1e-6):
    x_shape_og = x.shape
    # reshape input data into 2D tensor
    x = x.reshape(-1, x.shape[-1])
    if x.stride(-1) != 1:
        x = x.contiguous()
    assert z.shape == x_shape_og
    z = z.reshape(-1, z.shape[-1])
    if z.stride(-1) != 1:
        z = z.contiguous()
    weight = weight.contiguous()
    y, _ = _layer_norm_fwd(x, weight, eps, z=z)

    return y.reshape(x_shape_og)


def optimized_impl(
    *,
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return rms_norm_gated(x, weight, z=gate, eps=eps)
