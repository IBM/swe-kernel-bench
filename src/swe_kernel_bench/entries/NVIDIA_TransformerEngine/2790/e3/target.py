# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Fused mHC H-matrix scaling: single-pass Triton forward and backward kernels."""

import torch
import triton
import triton.language as tl

BLOCK_SIZE_M = 128
NUM_WARPS = 4
NUM_STAGES = 1


@triton.jit
def _mhc_scale_fwd_fused(
    h_ptr,  # (M, 2n + n^2), which is padded to (M, 32) in the last dimension
    a_ptr,  # (3,)
    b_ptr,  # (2n + n^2)
    ms_ptr,  # (M,)
    out_ptr,  # (M, 2n + n^2), which is padded to (M, 32) in the last dimension
    M,
    n,
    stride_hm,
    stride_hn,
    stride_a,
    stride_b,
    stride_ms,
    stride_out_m,
    stride_out_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    eps: tl.constexpr,
):
    pid = tl.program_id(0)

    tl.assume(M > 0)
    tl.assume(n == 4)
    tl.assume(stride_hm == 32)
    tl.assume(stride_hn == 1)
    tl.assume(stride_out_m == 32)
    tl.assume(stride_out_n == 1)
    tl.assume(stride_a == 1)
    tl.assume(stride_b == 1)
    tl.assume(stride_ms == 1)
    tl.assume(BLOCK_SIZE_N == 32)

    N = 2 * n + n * n

    offs_m = pid * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask_m = offs_m < M

    # Expand a to BLOCK_SIZE_N length
    offs_a = tl.zeros_like(cols)
    offs_a = tl.where((cols >= n) & (cols < 2 * n), 1, offs_a)
    offs_a = tl.where((cols >= 2 * n) & (cols < 2 * n + n * n), 2, offs_a)
    # Pick a[0] from a for the first 4 columns, a[1] for the next 4 columns,
    # and a[2] for the rest of the columns
    a = tl.load(
        a_ptr + offs_a * stride_a, mask=offs_a < 3, other=0.0
    )  # a[2*n + n*n:] is filled with garbage
    a = tl.where(cols < N, a, 0.0)  # Mask out the garbage values in a

    b = tl.load(b_ptr + cols * stride_b, mask=cols < N, other=0.0)  # (BLOCK_SIZE_N,)
    ms = tl.load(ms_ptr + offs_m * stride_ms, mask=mask_m, other=0.0)  # (BLOCK_SIZE_M,)
    # In projection kernel we use split-K so we only have the accumulated ms,
    # and now we need to take sqrt on the accumulated ms to obtain the RMSNorm denominator.
    rms = tl.sqrt(ms + eps)

    h = tl.load(
        h_ptr + offs_m[:, None] * stride_hm + cols[None, :] * stride_hn,
        mask=mask_m[:, None],
        other=0.0,
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    h = a[None, :] * h
    h = tl.fma(
        h, 1.0 / rms[:, None], b[None, :]
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_N), where the first 2n columns are H_pre and H_post,
    # and the rest are H_res
    h_sigmoid_pre = tl.sigmoid(h)
    h_sigmoid_post = 2 * h_sigmoid_pre

    # Use this mask to select h[:, :2n]
    h = tl.where(cols[None, :] < n, h_sigmoid_pre, h)
    h = tl.where((cols[None, :] >= n) & (cols[None, :] < 2 * n), h_sigmoid_post, h)

    tl.store(
        out_ptr + offs_m[:, None] * stride_out_m + cols[None, :] * stride_out_n,
        h,
        mask=mask_m[:, None],
    )


@triton.jit
def _mhc_scale_bwd_fused(
    grad_out_ptr,
    out_ptr,  # (M, 2n + n^2), which is padded to (M, 32) in the last dimension
    grad_h_ptr,
    h_ptr,  # (M, 2n + n^2), which is padded to (M, 32) in the last dimension
    grad_a_ptr,
    a_ptr,  # (3,)
    grad_b_ptr,  # (2n + n^2,)
    grad_ms_ptr,
    ms_ptr,  # (M,)
    M,
    n,
    stride_grad_out_m,
    stride_grad_out_n,
    stride_out_m,
    stride_out_n,
    stride_grad_hm,
    stride_grad_hn,
    stride_hm,
    stride_hn,
    stride_grad_a,
    stride_a,
    stride_grad_b,
    stride_grad_ms,
    stride_ms,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    eps: tl.constexpr,
):
    pid = tl.program_id(0)

    tl.assume(M > 0)
    tl.assume(n == 4)
    tl.assume(stride_grad_out_m == 32)
    tl.assume(stride_grad_out_n == 1)
    tl.assume(stride_out_m == 32)
    tl.assume(stride_out_n == 1)
    tl.assume(stride_grad_hm == 32)
    tl.assume(stride_grad_hn == 1)
    tl.assume(stride_hm == 32)
    tl.assume(stride_hn == 1)
    tl.assume(stride_grad_a == 1)
    tl.assume(stride_a == 1)
    tl.assume(stride_grad_b == 1)
    tl.assume(stride_grad_ms == 1)
    tl.assume(stride_ms == 1)
    tl.assume(BLOCK_SIZE_N == 32)

    N = 2 * n + n * n

    offs_m = pid * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask_m = offs_m < M
    mask_n = cols < N

    # Expand a to BLOCK_SIZE_N length
    offs_a = tl.zeros_like(cols)
    offs_a = tl.where((cols >= n) & (cols < 2 * n), 1, offs_a)
    offs_a = tl.where((cols >= 2 * n) & (cols < 2 * n + n * n), 2, offs_a)
    # Pick a[0] from a for the first 4 columns, a[1] for the next 4 columns,
    # and a[2] for the rest of the columns
    a = tl.load(
        a_ptr + offs_a * stride_a, mask=offs_a < 3, other=0.0
    )  # a[2*n + n*n:] is filled with garbage
    a = tl.where(cols < N, a, 0.0)  # Mask out the garbage values in a

    ms_offsets = offs_m
    ms_mask = mask_m
    ms = tl.load(ms_ptr + ms_offsets * stride_ms, mask=ms_mask, other=1.0)  # (BLOCK_SIZE_M,)
    rms = tl.sqrt(ms + eps)

    grad_out = tl.load(
        grad_out_ptr + offs_m[:, None] * stride_grad_out_m + cols[None, :] * stride_grad_out_n,
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_N)
    out = tl.load(
        out_ptr + offs_m[:, None] * stride_out_m + cols[None, :] * stride_out_n,
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_N)
    h = tl.load(
        h_ptr + offs_m[:, None] * stride_hm + cols[None, :] * stride_hn,
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    # Gradient of H before H_pre and H_post go through sigmoid
    grad_out_out = grad_out * out
    grad_h_pre = grad_out_out * (1 - out)
    grad_h_post = grad_out_out * 0.5 * (2 - out)
    grad_h = grad_out
    grad_h = tl.where(cols[None, :] < n, grad_h_pre, grad_h)
    grad_h = tl.where((cols[None, :] >= n) & (cols[None, :] < 2 * n), grad_h_post, grad_h)

    grad_a = tl.sum(h * grad_h / rms[:, None], axis=0).to(a.dtype)
    # Write grad_a[0:4].sum to grad_a_ptr[0], grad_a[4:8].sum to grad_a_ptr[1],
    # and grad_a[8:24].sum to grad_a_ptr[2]
    tl.atomic_add(grad_a_ptr, tl.where(cols[None, :] < n, grad_a, 0.0).sum(), sem="relaxed")
    tl.atomic_add(
        grad_a_ptr + stride_grad_a,
        tl.where((cols[None, :] >= n) & (cols[None, :] < 2 * n), grad_a, 0.0).sum(),
        sem="relaxed",
    )
    tl.atomic_add(
        grad_a_ptr + 2 * stride_grad_a,
        tl.where((cols[None, :] >= 2 * n) & (cols[None, :] < 2 * n + n * n), grad_a, 0.0).sum(),
        sem="relaxed",
    )

    grad_b = tl.sum(grad_h, axis=0).to(a.dtype)
    tl.atomic_add(grad_b_ptr + cols * stride_grad_b, grad_b, mask=cols < N, sem="relaxed")

    grad_rms = (tl.sum((-grad_h * h * a[None, :]), axis=1) / (rms * rms)).to(rms.dtype)
    grad_ms = grad_rms / (2 * rms)
    tl.store(grad_ms_ptr + ms_offsets * stride_grad_ms, grad_ms, mask=ms_mask)

    grad_h = a[None, :] * grad_h / rms[:, None]
    tl.store(
        grad_h_ptr + offs_m[:, None] * stride_grad_hm + cols[None, :] * stride_grad_hn,
        grad_h,
        mask=mask_m[:, None] & mask_n[None, :],
    )


class mHCScaleFusedOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, H, alpha, beta, ms, n):
        ctx.dtype = H.dtype
        H = H.to(torch.float32)
        alpha = alpha.to(torch.float32)
        beta = beta.to(torch.float32)
        ms = ms.to(torch.float32)

        M, _ = H.shape

        H = H.contiguous()
        beta = beta.contiguous()
        ms = ms.contiguous()

        out = torch.empty(
            (M, 32), device=H.device, dtype=H.dtype
        )  # Pad the output to 32 in the last dimension

        grid = (triton.cdiv(M, BLOCK_SIZE_M),)

        _mhc_scale_fwd_fused[grid](
            h_ptr=H,
            b_ptr=beta,
            a_ptr=alpha,
            ms_ptr=ms,
            out_ptr=out,
            M=M,
            n=n,
            stride_hm=32,
            stride_hn=1,
            stride_a=1,
            stride_b=1,
            stride_ms=1,
            stride_out_m=32,
            stride_out_n=1,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=32,
            eps=torch.finfo(ms.dtype).eps,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )

        ctx.save_for_backward(H, alpha, ms, out)
        ctx.n = n

        return out.to(ctx.dtype)  # Cast back to the original dtype of H

    @staticmethod
    def backward(ctx, grad_out):
        H, alpha, ms, out = ctx.saved_tensors
        n = ctx.n

        grad_out = grad_out.contiguous()
        grad_out = grad_out.to(torch.float32)

        M, _ = grad_out.shape
        N = 2 * n + n * n

        grad_h = torch.zeros(
            (M, 32), device=grad_out.device, dtype=grad_out.dtype
        )  # Pad the grad_h to 32 in the last dimension
        grad_alpha = torch.zeros((3,), device=grad_out.device, dtype=grad_out.dtype)
        grad_beta_padded = torch.zeros((1, 32), device=grad_out.device, dtype=grad_out.dtype)
        grad_beta = grad_beta_padded[
            :, :N
        ]  # Use only the first N elements for grad_beta, the rest are just padding
        grad_ms = torch.zeros((M,), device=grad_out.device, dtype=grad_out.dtype)

        grid = (triton.cdiv(M, BLOCK_SIZE_M),)

        _mhc_scale_bwd_fused[grid](
            grad_out_ptr=grad_out,
            out_ptr=out,
            grad_h_ptr=grad_h,
            h_ptr=H,
            grad_a_ptr=grad_alpha,
            a_ptr=alpha,
            grad_b_ptr=grad_beta,
            grad_ms_ptr=grad_ms,
            ms_ptr=ms,
            M=M,
            n=n,
            stride_grad_out_m=32,
            stride_grad_out_n=1,
            stride_out_m=32,
            stride_out_n=1,
            stride_grad_hm=32,
            stride_grad_hn=1,
            stride_hm=32,
            stride_hn=1,
            stride_grad_a=1,
            stride_a=1,
            stride_grad_b=1,
            stride_grad_ms=1,
            stride_ms=1,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=32,
            eps=torch.finfo(ms.dtype).eps,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )

        return (
            grad_h.to(ctx.dtype),
            grad_alpha.to(ctx.dtype),
            grad_beta.to(ctx.dtype),
            grad_ms.to(ctx.dtype),
            None,
        )


def mhc_fused_scale(H, alpha, beta, ms, n):
    out = mHCScaleFusedOp.apply(H, alpha, beta, ms, n)
    h_pre = out[..., :n]
    h_post = out[..., n : 2 * n]
    h_res = out[..., 2 * n : n * n + 2 * n]
    return h_pre, h_post, h_res


def optimized_impl(*, H_padded, alpha, beta, ms, grad_out, n):
    N = 2 * n + n * n

    with torch.enable_grad():
        H = H_padded.detach().requires_grad_(True)
        alpha_ = alpha.detach().requires_grad_(True)
        beta_ = beta.detach().requires_grad_(True)
        ms_ = ms.detach().requires_grad_(True)

        h_pre, h_post, h_res = mhc_fused_scale(H, alpha_, beta_, ms_, n)

        out = torch.cat([h_pre, h_post, h_res], dim=-1)
        grad_H, grad_alpha, grad_beta, grad_ms = torch.autograd.grad(
            out, (H, alpha_, beta_, ms_), grad_outputs=grad_out[:, :N]
        )

    return (
        h_pre.detach(),
        h_post.detach(),
        h_res.detach(),
        grad_H[:, :N],
        grad_alpha,
        grad_beta,
        grad_ms,
    )
