# Upstream legal notices.
# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Cross entropy loss and input gradient with PyTorch's cross_entropy."""

import torch


def source_impl(
    *,
    _input: torch.Tensor,
    target: torch.Tensor,
    label_smoothing: float = 0.0,
):
    """Compute the mean cross entropy loss and the gradient w.r.t. the logits.

    _input is (B, SQ, V) logits, target is (B, SQ) class indices.
    Returns (loss, grad) with grad shaped like _input.
    """

    B, SQ, V = _input.shape

    labels = target.reshape(B * SQ)

    with torch.enable_grad():
        logits = _input.reshape(B * SQ, V).clone().detach().requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(
            logits, labels, label_smoothing=label_smoothing, reduction="mean"
        )
        (grad,) = torch.autograd.grad(loss, logits)

    return loss.detach(), grad.reshape(B, SQ, V)
