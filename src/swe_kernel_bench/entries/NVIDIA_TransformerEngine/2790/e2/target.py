# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Fused Triton log-space Sinkhorn-Knopp normalization for mHC (forward + backward)."""

import itertools
import os

import torch
import triton
import triton.language as tl


def sinkhorn_config():
    block = [256, 1024]
    warps = [2, 8]
    stages = [2, 4]
    configs = []
    for b, w, s in itertools.product(block, warps, stages):
        configs.append(triton.Config({"BLOCK_SIZE": b}, num_warps=w, num_stages=s))
    if os.environ.get("NVTE_DISABLE_TRITON_AUTOTUNING", "0") == "1":
        configs = configs[:1]
    return configs


@triton.autotune(
    configs=sinkhorn_config(),
    key=["M"],
)
@triton.jit
def _mhc_sinkhorn_fwd_fused_recompute(
    x_ptr,  # (M, n*n)
    output_ptr,  # (M, n*n)
    stride_xm,
    stride_xn,
    stride_out_m,
    stride_out_n,
    M,
    n: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    iters,
):
    pid = tl.program_id(0)

    tl.static_assert(BLOCK_SIZE % (n * n) == 0, "BLOCK_SIZE must be divisible by n*n")
    tl.assume(M > 0 and iters > 0)
    tl.assume(n == 4)

    BATCH_SIZE: tl.constexpr = BLOCK_SIZE // (n * n)

    offs_batch = pid * BATCH_SIZE + tl.arange(0, BATCH_SIZE)
    offs_nn = tl.arange(0, n * n)
    mask_batch = offs_batch < M

    x_ptrs = x_ptr + offs_batch[:, None] * stride_xm + offs_nn[None, :] * stride_xn
    x = tl.load(x_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    x = tl.reshape(x, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    log_mu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    log_nu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    f = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    g = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    for _ in range(iters):
        # Update f: logsumexp over the column dimension (1)
        f = x + g[:, None, :]  # Broadcast g to (BATCH_SIZE, n, n)
        f_max = tl.max(f, axis=2)
        f = tl.log(tl.sum(tl.exp(f - f_max[:, :, None]), axis=2))  # logsumexp over columns
        f = log_mu - f - f_max

        # Update g: logsumexp over the row dimension (2)
        g = x + f[:, :, None]  # Broadcast f to (BATCH_SIZE, n, n)
        g_max = tl.max(g, axis=1)
        g = tl.log(tl.sum(tl.exp(g - g_max[:, None, :]), axis=1))  # logsumexp over rows
        g = log_nu - g - g_max

    log_P = f[:, :, None] + x + g[:, None, :]
    log_P = tl.reshape(
        log_P,
        (
            BATCH_SIZE,
            n * n,
        ),
    )
    P = tl.exp(log_P)

    output_ptrs = output_ptr + offs_batch[:, None] * stride_out_m + offs_nn[None, :] * stride_out_n
    tl.store(output_ptrs, P, mask=mask_batch[:, None])


@triton.autotune(
    configs=sinkhorn_config(),
    key=["M"],
)
@triton.jit
def _mhc_sinkhorn_bwd_fused_recompute(
    grad_out_ptr,
    output_ptr,
    grad_x_ptr,
    x_ptr,
    hist_f_ptr,
    hist_g_ptr,
    stride_grad_out_m,
    stride_grad_out_n,
    stride_out_m,
    stride_out_n,
    stride_grad_xm,
    stride_grad_xn,
    stride_xm,
    stride_xn,
    M,
    n: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    iters,
):
    pid = tl.program_id(0)

    tl.static_assert(BLOCK_SIZE % (n * n) == 0, "BLOCK_SIZE must be divisible by n*n")
    tl.assume(M > 0 and iters > 0)
    tl.assume(n == 4)

    BATCH_SIZE: tl.constexpr = BLOCK_SIZE // (n * n)  # Assume there's no remainder for simplicity

    offs_batch = pid * BATCH_SIZE + tl.arange(0, BATCH_SIZE)
    offs_nn = tl.arange(0, n * n)
    offs_n_hist = tl.arange(0, n)
    mask_batch = offs_batch < M

    x_ptrs = x_ptr + offs_batch[:, None] * stride_xm + offs_nn[None, :] * stride_xn
    x = tl.load(x_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    x = tl.reshape(x, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    P_ptrs = output_ptr + offs_batch[:, None] * stride_out_m + offs_nn[None, :] * stride_out_n
    P = tl.load(P_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    P = tl.reshape(P, (BATCH_SIZE, n, n))

    grad_out_ptrs = (
        grad_out_ptr
        + offs_batch[:, None] * stride_grad_out_m
        + offs_nn[None, :] * stride_grad_out_n
    )
    grad_out = tl.load(grad_out_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    grad_out = tl.reshape(grad_out, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    sbn = M * n

    # Recompute the full history of f and g
    log_mu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    log_nu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    f = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    g = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    f_hist_ptrs = hist_f_ptr + offs_batch[:, None] * n + offs_n_hist[None, :]
    g_hist_ptrs = hist_g_ptr + offs_batch[:, None] * n + offs_n_hist[None, :]
    tl.store(f_hist_ptrs, f, mask=mask_batch[:, None])
    tl.store(g_hist_ptrs, g, mask=mask_batch[:, None])

    for iter_idx in range(iters):
        # Update f: logsumexp over the column dimension (1)
        f = x + g[:, None, :]  # Broadcast g to (BATCH_SIZE, n, n)
        f_max = tl.max(f, axis=2)
        f = tl.log(tl.sum(tl.exp(f - f_max[:, :, None]), axis=2))  # logsumexp over columns
        f = log_mu - f - f_max

        f_hist_ptrs = (
            hist_f_ptr + (iter_idx + 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        tl.store(f_hist_ptrs, f, mask=mask_batch[:, None])

        # Update g: logsumexp over the row dimension (2)
        g = x + f[:, :, None]  # Broadcast f to (BATCH_SIZE, n, n)
        g_max = tl.max(g, axis=1)
        g = tl.log(tl.sum(tl.exp(g - g_max[:, None, :]), axis=1))  # logsumexp over rows
        g = log_nu - g - g_max

        g_hist_ptrs = (
            hist_g_ptr + (iter_idx + 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        tl.store(g_hist_ptrs, g, mask=mask_batch[:, None])

    # Backward pass
    grad_log_P = grad_out * P  # (BATCH_SIZE, n, n)
    zeros = tl.zeros_like(grad_log_P)
    grad_g = tl.sum(grad_log_P, axis=1)  # (BATCH_SIZE, n)
    grad_x = grad_log_P

    g_hist_ptrs = hist_g_ptr + iters * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
    g = tl.load(g_hist_ptrs, mask=mask_batch[:, None], other=0.0)
    g = tl.reshape(g, (BATCH_SIZE, n))

    for iter_idx in range(iters, 0, -1):
        f_hist_ptrs = hist_f_ptr + iter_idx * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        f = tl.load(f_hist_ptrs, mask=mask_batch[:, None], other=0.0)
        f = tl.reshape(f, (BATCH_SIZE, n))

        g_hist_ptrs = (
            hist_g_ptr + (iter_idx - 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        g_next = tl.load(g_hist_ptrs, mask=mask_batch[:, None], other=0.0)
        g_next = tl.reshape(g_next, (BATCH_SIZE, n))

        term_g = -grad_g[:, None, :] * tl.exp(f[:, :, None] + x + g[:, None, :])
        grad_f = tl.sum(term_g + grad_log_P, axis=2)  # (BATCH_SIZE, n)
        # Only the last iteration's f will contribute to gradients with both grad_g1 and grad_log_P
        grad_log_P = zeros  # Zero out grad_log_P for next iterations

        g = g_next

        term_f = -grad_f[:, :, None] * tl.exp(f[:, :, None] + x + g[:, None, :])
        grad_g = tl.sum(term_f, axis=1)  # (BATCH_SIZE, n)

        grad_x += term_f + term_g

    grad_x_ptrs = (
        grad_x_ptr + offs_batch[:, None] * stride_grad_xm + offs_nn[None, :] * stride_grad_xn
    )
    tl.store(
        grad_x_ptrs,
        tl.reshape(
            grad_x,
            (
                BATCH_SIZE,
                n * n,
            ),
        ),
        mask=mask_batch[:, None],
    )


@triton.autotune(
    configs=sinkhorn_config(),
    key=["M"],
)
@triton.jit
def _mhc_sinkhorn_fwd_fused(
    x_ptr,  # (M, n*n)
    output_ptr,  # (M, n*n)
    hist_f_ptr,  # (iters+1, M, n)
    hist_g_ptr,  # (iters+1, M, n)
    stride_xm,
    stride_xn,
    stride_out_m,
    stride_out_n,
    M,
    n: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    iters,
):
    pid = tl.program_id(0)

    tl.static_assert(BLOCK_SIZE % (n * n) == 0, "BLOCK_SIZE must be divisible by n*n")
    tl.assume(M > 0 and iters > 0)
    tl.assume(n == 4)

    BATCH_SIZE: tl.constexpr = BLOCK_SIZE // (n * n)  # Assume there's no remainder for simplicity

    offs_batch = pid * BATCH_SIZE + tl.arange(0, BATCH_SIZE)
    offs_nn = tl.arange(0, n * n)
    offs_n_hist = tl.arange(0, n)
    mask_batch = offs_batch < M

    x_ptrs = x_ptr + offs_batch[:, None] * stride_xm + offs_nn[None, :] * stride_xn
    x = tl.load(x_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    x = tl.reshape(x, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    log_mu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    log_nu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    f = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    g = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    sbn = M * n

    # Store the initial f and g to history
    f_hist_ptrs = hist_f_ptr + offs_batch[:, None] * n + offs_n_hist[None, :]
    g_hist_ptrs = hist_g_ptr + offs_batch[:, None] * n + offs_n_hist[None, :]
    tl.store(f_hist_ptrs, f, mask=mask_batch[:, None])
    tl.store(g_hist_ptrs, g, mask=mask_batch[:, None])

    for iter_idx in range(iters):
        # Update f: logsumexp over the column dimension (1)
        f = x + g[:, None, :]  # Broadcast g to (BATCH_SIZE, n, n)
        f_max = tl.max(f, axis=2)
        f = tl.log(tl.sum(tl.exp(f - f_max[:, :, None]), axis=2))  # logsumexp over columns
        f = log_mu - f - f_max

        f_hist_ptrs = (
            hist_f_ptr + (iter_idx + 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        tl.store(f_hist_ptrs, f, mask=mask_batch[:, None])

        # Update g: logsumexp over the row dimension (2)
        g = x + f[:, :, None]  # Broadcast f to (BATCH_SIZE, n, n)
        g_max = tl.max(g, axis=1)
        g = tl.log(tl.sum(tl.exp(g - g_max[:, None, :]), axis=1))  # logsumexp over rows
        g = log_nu - g - g_max

        g_hist_ptrs = (
            hist_g_ptr + (iter_idx + 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        tl.store(g_hist_ptrs, g, mask=mask_batch[:, None])

    log_P = f[:, :, None] + x + g[:, None, :]
    log_P = tl.reshape(
        log_P,
        (
            BATCH_SIZE,
            n * n,
        ),
    )
    P = tl.exp(log_P)

    output_ptrs = output_ptr + offs_batch[:, None] * stride_out_m + offs_nn[None, :] * stride_out_n
    tl.store(output_ptrs, P, mask=mask_batch[:, None])


@triton.autotune(
    configs=sinkhorn_config(),
    key=["M"],
)
@triton.jit
def _mhc_sinkhorn_bwd_fused(
    grad_out_ptr,  # (M, n*n)
    output_ptr,  # (M, n*n)
    grad_x_ptr,  # (M, n*n)
    x_ptr,  # (M, n*n)
    hist_f_ptr,  # (iters+1, M, n)
    hist_g_ptr,  # (iters+1, M, n)
    stride_grad_out_m,
    stride_grad_out_n,
    stride_out_m,
    stride_out_n,
    stride_grad_xm,
    stride_grad_xn,
    stride_xm,
    stride_xn,
    M,
    n: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    iters,
):
    pid = tl.program_id(0)

    tl.static_assert(BLOCK_SIZE % (n * n) == 0, "BLOCK_SIZE must be divisible by n*n")
    tl.assume(M > 0 and iters > 0)
    tl.assume(n == 4)

    BATCH_SIZE: tl.constexpr = BLOCK_SIZE // (n * n)  # Assume there's no remainder for simplicity

    offs_batch = pid * BATCH_SIZE + tl.arange(0, BATCH_SIZE)
    offs_nn = tl.arange(0, n * n)
    offs_n_hist = tl.arange(0, n)
    mask_batch = offs_batch < M

    x_ptrs = x_ptr + offs_batch[:, None] * stride_xm + offs_nn[None, :] * stride_xn
    x = tl.load(x_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    x = tl.reshape(x, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    P_ptrs = output_ptr + offs_batch[:, None] * stride_out_m + offs_nn[None, :] * stride_out_n
    P = tl.load(P_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    P = tl.reshape(P, (BATCH_SIZE, n, n))

    grad_out_ptrs = (
        grad_out_ptr
        + offs_batch[:, None] * stride_grad_out_m
        + offs_nn[None, :] * stride_grad_out_n
    )
    grad_out = tl.load(grad_out_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    grad_out = tl.reshape(grad_out, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    sbn = M * n

    # Backward pass
    grad_log_P = grad_out * P  # (BATCH_SIZE, n, n)
    zeros = tl.zeros_like(grad_log_P)
    grad_g = tl.sum(grad_log_P, axis=1)  # (BATCH_SIZE, n)
    grad_x = grad_log_P

    g_hist_ptrs = hist_g_ptr + iters * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
    g = tl.load(g_hist_ptrs, mask=mask_batch[:, None], other=0.0)
    g = tl.reshape(g, (BATCH_SIZE, n))

    for iter_idx in range(iters, 0, -1):
        f_hist_ptrs = hist_f_ptr + iter_idx * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        f = tl.load(f_hist_ptrs, mask=mask_batch[:, None], other=0.0)
        f = tl.reshape(f, (BATCH_SIZE, n))

        g_hist_ptrs = (
            hist_g_ptr + (iter_idx - 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        g_next = tl.load(g_hist_ptrs, mask=mask_batch[:, None], other=0.0)
        g_next = tl.reshape(g_next, (BATCH_SIZE, n))

        term_g = -grad_g[:, None, :] * tl.exp(f[:, :, None] + x + g[:, None, :])
        grad_f = tl.sum(term_g + grad_log_P, axis=2)  # (BATCH_SIZE, n)
        # Only the last iteration's f will contribute to gradients with both grad_g1 and grad_log_P
        grad_log_P = zeros  # Zero out grad_log_P for next iterations

        g = g_next

        term_f = -grad_f[:, :, None] * tl.exp(f[:, :, None] + x + g[:, None, :])
        grad_g = tl.sum(term_f, axis=1)  # (BATCH_SIZE, n)

        grad_x += term_f + term_g

    grad_x_ptrs = (
        grad_x_ptr + offs_batch[:, None] * stride_grad_xm + offs_nn[None, :] * stride_grad_xn
    )
    tl.store(
        grad_x_ptrs,
        tl.reshape(
            grad_x,
            (
                BATCH_SIZE,
                n * n,
            ),
        ),
        mask=mask_batch[:, None],
    )


def _sinkhorn_forward(H_res, n, recompute_hist, iters):
    s, b, _, _ = H_res.shape

    out_dtype = H_res.dtype
    H_res = H_res.to(torch.float32)
    H_res = H_res.contiguous().view(s * b, n * n)

    hist_f, hist_g = None, None
    if not recompute_hist:
        # History buffers: (iters+1, s, b, n)
        hist_f = torch.empty((iters + 1, s, b, n), device=H_res.device, dtype=H_res.dtype)
        hist_g = torch.empty((iters + 1, s, b, n), device=H_res.device, dtype=H_res.dtype)
    H_res_out = torch.empty_like(H_res)  # (s*b, n*n)

    grid = lambda META: (triton.cdiv(s * b * n * n, META["BLOCK_SIZE"]),)

    if recompute_hist:
        _mhc_sinkhorn_fwd_fused_recompute[grid](
            x_ptr=H_res,
            output_ptr=H_res_out,
            stride_xm=n * n,
            stride_xn=1,
            stride_out_m=n * n,
            stride_out_n=1,
            M=s * b,
            n=n,
            iters=iters,
        )
    else:
        _mhc_sinkhorn_fwd_fused[grid](
            x_ptr=H_res,
            output_ptr=H_res_out,
            hist_f_ptr=hist_f,
            hist_g_ptr=hist_g,
            stride_xm=n * n,
            stride_xn=1,
            stride_out_m=n * n,
            stride_out_n=1,
            M=s * b,
            n=n,
            iters=iters,
        )

    return H_res, H_res_out, hist_f, hist_g, out_dtype


def _sinkhorn_backward(grad_out, H_res, H_res_out, hist_f, hist_g, n, recompute_hist, iters,
                       out_dtype):
    s, b, _, _ = grad_out.shape
    M = s * b

    if recompute_hist:
        hist_f = torch.empty((iters + 1, s, b, n), device=H_res.device, dtype=H_res.dtype)
        hist_g = torch.empty((iters + 1, s, b, n), device=H_res.device, dtype=H_res.dtype)

    grad_res_out = grad_out.clone().contiguous().view(M, n * n)

    grad_res = torch.empty_like(H_res)

    grid = lambda META: (triton.cdiv(M * n * n, META["BLOCK_SIZE"]),)

    if recompute_hist:
        _mhc_sinkhorn_bwd_fused_recompute[grid](
            grad_out_ptr=grad_res_out,
            output_ptr=H_res_out,
            grad_x_ptr=grad_res,
            x_ptr=H_res,
            hist_f_ptr=hist_f,
            hist_g_ptr=hist_g,
            stride_grad_out_m=n * n,
            stride_grad_out_n=1,
            stride_out_m=n * n,
            stride_out_n=1,
            stride_grad_xm=n * n,
            stride_grad_xn=1,
            stride_xm=n * n,
            stride_xn=1,
            M=M,
            n=n,
            iters=iters,
        )
    else:
        _mhc_sinkhorn_bwd_fused[grid](
            grad_out_ptr=grad_res_out,
            output_ptr=H_res_out,
            grad_x_ptr=grad_res,
            x_ptr=H_res,
            hist_f_ptr=hist_f,
            hist_g_ptr=hist_g,
            stride_grad_out_m=n * n,
            stride_grad_out_n=1,
            stride_out_m=n * n,
            stride_out_n=1,
            stride_grad_xm=n * n,
            stride_grad_xn=1,
            stride_xm=n * n,
            stride_xn=1,
            M=M,
            n=n,
            iters=iters,
        )

    return grad_res.view(s, b, n, n).to(out_dtype)


def optimized_impl(*, H_res, grad_out, n=4, iters=20, recompute=True):
    assert n == 4, "Only n=4 is supported in this implementation"
    s, b = H_res.shape[:2]

    H_res_flat, H_res_out, hist_f, hist_g, out_dtype = _sinkhorn_forward(
        H_res, n, recompute, iters
    )
    out = H_res_out.view(s, b, n, n).to(out_dtype)

    grad_res = _sinkhorn_backward(
        grad_out, H_res_flat, H_res_out, hist_f, hist_g, n, recompute, iters, out_dtype
    )

    return out, grad_res
