# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# End upstream legal notices.

from typing import Tuple

import torch


def _unravel_indices(flat_indices: torch.Tensor,
                     shape: Tuple[int, ...]) -> Tuple[torch.Tensor, ...]:
    """
    Unravel indices into multiple dimensions.
    """
    d3 = shape[3]
    i3 = flat_indices % d3
    flat_indices = flat_indices // d3
    d2 = shape[2]
    i2 = flat_indices % d2
    flat_indices = flat_indices // d2
    d1 = shape[1]
    i1 = flat_indices % d1
    flat_indices = flat_indices // d1
    i0 = flat_indices
    return i0, i1, i2, i3


def source_impl(*, k_fp8_bytes: torch.Tensor, k_scale_bytes: torch.Tensor,
                k_cache: torch.Tensor, slot_mapping_fp8: torch.Tensor,
                slot_mapping_scale: torch.Tensor) -> torch.Tensor:
    """
    Insert/append k values and scales into the indexer k cache using pre-computed slot mappings.
    Uses flat byte indices with vectorized scatter.
    """
    num_tokens = k_fp8_bytes.shape[0]
    head_dim = k_fp8_bytes.shape[1]
    scale_size = k_scale_bytes.shape[1]

    # Scatter FP8 data
    flat_indices_fp8 = slot_mapping_fp8[:num_tokens]
    byte_offsets = torch.arange(head_dim, device=k_cache.device).unsqueeze(
        0)  # [1, head_dim]
    scatter_indices_fp8 = flat_indices_fp8.unsqueeze(
        1) + byte_offsets  # [num_tokens, head_dim]
    scatter_indices_fp8 = _unravel_indices(scatter_indices_fp8, k_cache.shape)
    k_cache[scatter_indices_fp8] = k_fp8_bytes

    flat_indices_scale = slot_mapping_scale[:num_tokens]
    byte_offsets = torch.arange(
        scale_size, device=k_cache.device).unsqueeze(0)  # [1, scale_size]
    scatter_indices_scale = flat_indices_scale.unsqueeze(
        1) + byte_offsets  # [num_tokens, scale_size]
    scatter_indices_scale = _unravel_indices(scatter_indices_scale,
                                            k_cache.shape)
    k_cache[scatter_indices_scale] = k_scale_bytes

    return k_cache
