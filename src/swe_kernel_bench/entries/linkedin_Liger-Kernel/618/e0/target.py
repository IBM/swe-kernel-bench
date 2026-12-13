# Upstream legal notices.
# Copyright 2024 LinkedIn Corporation
# All Rights Reserved.
# Redistribution and use in source and binary forms, with or
# without modification, are permitted provided that the following
# conditions are met:
# 1. Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above
# copyright notice, this list of conditions and the following
# disclaimer in the documentation and/or other materials provided
# with the distribution.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# End upstream legal notices.

"""Dynamic Tanh (DyT) fused Triton forward/backward kernels."""

import functools

import torch
import triton
import triton.language as tl

from triton.language.extra.libdevice import tanh


def is_hip() -> bool:
    return torch.version.hip is not None


def calculate_settings(n):
    MAX_FUSED_SIZE = 65536
    BLOCK_SIZE = triton.next_power_of_2(n)
    if BLOCK_SIZE > MAX_FUSED_SIZE:
        raise RuntimeError(
            f"Cannot launch Triton kernel since n = {n} exceeds the recommended Triton blocksize = {MAX_FUSED_SIZE}."
        )

    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32 if not is_hip() else 16
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8
    return BLOCK_SIZE, num_warps


def ensure_contiguous(fn):
    @functools.wraps(fn)
    def wrapper(ctx, *args, **kwargs):
        def maybe_to_contiguous(x):
            return x.contiguous() if isinstance(x, torch.Tensor) else x

        args = [maybe_to_contiguous(arg) for arg in args]
        kwargs = {k: maybe_to_contiguous(v) for k, v in kwargs.items()}
        return fn(ctx, *args, **kwargs)

    return wrapper


@triton.jit
def _dyt_fwd_kernel(
    x_ptr,
    x_row_stride,
    alpha_ptr,
    gamma_ptr,
    beta_ptr,
    y_ptr,
    y_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Reference:
    https://arxiv.org/abs/2503.10622

    Shapes:
        - x: (BT, C)
        - alpha: (1)
        - gamma: (C)
        - beta: (C)
    """
    row_idx = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols

    x_ptr += row_idx * x_row_stride
    y_ptr += row_idx * y_row_stride

    alpha = tl.load(alpha_ptr)
    gamma = tl.load(gamma_ptr + offsets, mask=mask)
    beta = tl.load(beta_ptr + offsets, mask=mask)
    x = tl.load(x_ptr + offsets, mask=mask)
    y = gamma * tanh((alpha * x).cast(tl.float32)) + beta
    tl.store(y_ptr + offsets, y, mask=mask)


@triton.jit
def _dyt_bwd_kernel(
    x_ptr,
    x_row_stride,
    dy_ptr,
    dy_row_stride,
    dx_ptr,
    dx_row_stride,
    alpha_ptr,
    dalpha_ptr,
    gamma_ptr,
    dgamma_ptr,
    dgamma_row_stride,
    n_cols,
    n_rows,
    ROWS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Reference:
    https://arxiv.org/abs/2503.10622

    Shapes:
        - x: (BT, C)
        - alpha: (1)
        - gamma: (C)
        - dx: (BT, C)
        - dy: (BT, C)
        - dgamma: (sm_count, C)
        - dalpha: (sm_count,)
    """
    # d(gamma * tanh(alpha * x) + beta) / dx
    # = gamma * (1 - tanh^2(alpha * x)) * alpha
    # d(gamma * tanh(alpha * x) + beta) / dalpha
    # = gamma * (1 - tanh^2(alpha * x)) * x
    # d(gamma * tanh(alpha * x) + beta) / dgamma
    # = tanh(alpha * x)
    # d(gamma * tanh(alpha * x)) / dbeta = 1
    pid = tl.program_id(0)

    row_start = pid * ROWS_PER_PROGRAM
    row_end = min((pid + 1) * ROWS_PER_PROGRAM, n_rows)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols

    dalpha = 0.0
    dgamma = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    x_ptr += row_start * x_row_stride
    dx_ptr += row_start * dx_row_stride
    dy_ptr += row_start * dy_row_stride
    alpha = tl.load(alpha_ptr)
    gamma = tl.load(gamma_ptr + offsets, mask=mask, other=0.0)

    for _ in tl.range(row_start, row_end):
        dy = tl.load(dy_ptr + offsets, mask=mask, other=0.0)
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        tanh_ax = tanh((alpha * x).cast(tl.float32))
        sech2_ax = 1 - tanh_ax * tanh_ax

        dx = dy * gamma * sech2_ax * alpha
        dalpha += tl.sum(dy * gamma * sech2_ax * x)
        dgamma += dy * tanh_ax
        tl.store(dx_ptr + offsets, dx, mask=mask)

        dy_ptr += dy_row_stride
        x_ptr += x_row_stride
        dx_ptr += dx_row_stride

    tl.store(dgamma_ptr + pid * dgamma_row_stride + offsets, dgamma, mask=mask)
    tl.store(dalpha_ptr + pid, dalpha)


def liger_dyt_fwd(x, alpha, gamma, beta):
    shape = x.shape
    dim = shape[-1]
    x = x.view(-1, dim)
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    BLOCK_SIZE, num_warps = calculate_settings(n_cols)
    _dyt_fwd_kernel[(n_rows,)](
        x_ptr=x,
        alpha_ptr=alpha,
        gamma_ptr=gamma,
        beta_ptr=beta,
        y_ptr=y,
        x_row_stride=x.stride(0),
        y_row_stride=y.stride(0),
        n_cols=n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return y.view(*shape)


def liger_dyt_bwd(dy, x, alpha, gamma):
    shape = dy.shape
    dtype = x.dtype
    dim = shape[-1]
    dy = dy.view(-1, dim)
    x = x.view(-1, dim)
    n_rows, n_cols = dy.shape
    BLOCK_SIZE, num_warps = calculate_settings(n_cols)
    sm_count = 1
    if x.device.type == "cuda":
        sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count
    elif x.device.type == "xpu":
        sm_count = torch.xpu.get_device_properties(x.device).gpu_subslice_count
    if n_cols > BLOCK_SIZE:
        raise RuntimeError(
            f"Feature dimension {dim} exceeds maximum supported size of {BLOCK_SIZE}. Consider using a smaller feature dimension."
        )

    dx = torch.empty_like(x, dtype=torch.float32)
    _dalpha = torch.empty((sm_count,), dtype=torch.float32, device=x.device)
    _dgamma = torch.empty((sm_count, n_cols), dtype=torch.float32, device=x.device)

    grid = (sm_count,)
    rows_per_program = triton.cdiv(n_rows, sm_count)
    _dyt_bwd_kernel[grid](
        x_ptr=x,
        x_row_stride=x.stride(0),
        dy_ptr=dy,
        dy_row_stride=dy.stride(0),
        dx_ptr=dx,
        dx_row_stride=dx.stride(0),
        alpha_ptr=alpha,
        dalpha_ptr=_dalpha,
        gamma_ptr=gamma,
        dgamma_ptr=_dgamma,
        dgamma_row_stride=_dgamma.stride(0),
        n_cols=n_cols,
        n_rows=n_rows,
        ROWS_PER_PROGRAM=rows_per_program,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    dalpha = _dalpha.sum(dim=0, keepdim=True).to(dtype)
    dgamma = _dgamma.sum(dim=0).to(dtype)
    dbeta = dy.sum(dim=0).to(dtype)
    return dx.view(*shape), dalpha, dgamma, dbeta


class LigerDyTFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, x, alpha, gamma, beta):
        y = liger_dyt_fwd(x, alpha, gamma, beta)
        ctx.save_for_backward(x, alpha, gamma)
        return y

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_output):
        x, alpha, gamma = ctx.saved_tensors
        dx, dalpha, dgamma, dbeta = liger_dyt_bwd(
            grad_output,
            x,
            alpha,
            gamma,
        )

        return (dx, dalpha, dgamma, dbeta)


def optimized_impl(*, x, alpha, gamma, beta, dy, mode):
    # mode == "forward": forward pass only.
    # mode == "full":    forward pass followed by the backward pass.
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        alpha = alpha.detach().requires_grad_(True)
        gamma = gamma.detach().requires_grad_(True)
        beta = beta.detach().requires_grad_(True)

        y = LigerDyTFunction.apply(x, alpha, gamma, beta)

        if mode == "forward":
            return (y,)

        dx, dalpha, dgamma, dbeta = torch.autograd.grad(
            outputs=y,
            inputs=(x, alpha, gamma, beta),
            grad_outputs=dy,
        )
    return (y, dx, dalpha, dgamma, dbeta)
