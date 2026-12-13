# Upstream legal notices.
# Copyright (c) 2022-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""QKV preparation for FlashAttention."""

from typing import Tuple

import torch


def source_impl(
    *,
    query_layer: torch.Tensor,
    key_layer: torch.Tensor,
    value_layer: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert q, k, v from an interleaved (s, b, ...) layout to separate
    contiguous q, k, v tensors in (b, s, ...) layout."""
    query_layer, key_layer, value_layer = [x.transpose(0, 1).contiguous()
                   for x in (query_layer, key_layer, value_layer)]

    return query_layer, key_layer, value_layer
