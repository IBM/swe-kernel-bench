# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Grouped dbias / dscales gradients with per-token scaled bias."""

from typing import Sequence, Tuple

import torch


def source_impl(
    *,
    dy: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    split_sizes: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """dbias[g] = sum_i(dy[i] * scales[i]), dscales[i] = dot(dy[i], bias[g(i)])."""
    split_sizes_int = [int(s) for s in split_sizes]
    num_groups = bias.shape[0]

    dy_splits = torch.split(dy, split_sizes_int)
    scales_splits = torch.split(scales, split_sizes_int)

    grad_biases = []
    grad_scales = []
    for group_idx in range(num_groups):
        dy_s = dy_splits[group_idx].reshape(-1, dy.size(-1))
        scales_s = scales_splits[group_idx]
        dy_f32 = dy_s.to(torch.float32)
        grad_biases.append((dy_f32 * scales_s.unsqueeze(-1)).sum(dim=0))
        grad_scales.append((dy_f32 * bias[group_idx].to(torch.float32).unsqueeze(0)).sum(-1))

    dbias = torch.stack(grad_biases)
    dscales = torch.cat(grad_scales) if num_groups > 0 else scales.new_zeros(0)
    return dbias, dscales
