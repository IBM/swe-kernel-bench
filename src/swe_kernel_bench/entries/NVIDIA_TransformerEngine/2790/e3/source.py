# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Reference mHC H-matrix scaling: slice H, then scale / normalize / bias / activate each slice."""

import torch
import torch.nn.functional as F


def mhc_scale_ref(H, alpha, beta, ms, n):
    """
    Reference operator for mHC's H matrices scaling operation

    :param: H: (M, 2n + n^2), the unprocessed H matrices where M = s * b
    :param: alpha: (3,), three scalar parameters
    :param: beta: (1, 2n + n^2), bias term
    :param: ms: (M,), the denominator for RMSNorm
    :param: n: int, the width of Hyper-Connection

    :return Hs: (M, 2n + n^2), the processed H matrices
    """

    input_dtype = H.dtype
    H = H.to(torch.float32)
    alpha = alpha.to(torch.float32)
    beta = beta.to(torch.float32)
    eps = torch.finfo(torch.float32).eps
    rms = torch.sqrt(ms + eps)  # (M,)
    rms = rms.to(torch.float32)

    H_pre = H[:, :n]  # (M, n)
    H_post = H[:, n : 2 * n]  # (M, n)
    H_res = H[:, 2 * n :]  # (M, n^2)

    beta_pre = beta[0, :n]
    beta_post = beta[0, n : 2 * n]
    beta_res = beta[0, 2 * n : 2 * n + n * n]

    alpha_pre, alpha_post, alpha_res = alpha[0], alpha[1], alpha[2]

    H_pre = H_pre * alpha_pre
    H_post = H_post * alpha_post
    H_res = H_res * alpha_res

    H_pre = H_pre / rms[:, None]
    H_post = H_post / rms[:, None]
    H_res = H_res / rms[:, None]

    H_pre = H_pre + beta_pre
    H_post = H_post + beta_post
    H_res = H_res + beta_res

    H_pre = F.sigmoid(H_pre)
    H_post = 2 * F.sigmoid(H_post)

    return H_pre.to(input_dtype), H_post.to(input_dtype), H_res.to(input_dtype)


def source_impl(*, H_padded, alpha, beta, ms, grad_out, n):
    N = 2 * n + n * n

    with torch.enable_grad():
        H = H_padded[:, :N].detach().requires_grad_(True)
        alpha_ = alpha.detach().requires_grad_(True)
        beta_ = beta.detach().requires_grad_(True)
        ms_ = ms.detach().requires_grad_(True)

        H_pre, H_post, H_res = mhc_scale_ref(H, alpha_, beta_, ms_, n)

        out = torch.cat([H_pre, H_post, H_res], dim=-1)
        grad_H, grad_alpha, grad_beta, grad_ms = torch.autograd.grad(
            out, (H, alpha_, beta_, ms_), grad_outputs=grad_out[:, :N]
        )

    return (
        H_pre.detach(),
        H_post.detach(),
        H_res.detach(),
        grad_H,
        grad_alpha,
        grad_beta,
        grad_ms,
    )
