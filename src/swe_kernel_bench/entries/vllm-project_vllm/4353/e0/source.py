# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Scatter per-token key/value tensors into a paged NHD-layout KV cache."""

import torch


def source_impl(
    *,
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    num_tokens = key.shape[0]
    block_size = k_cache.shape[1]

    block_indicies = torch.div(slot_mapping, block_size, rounding_mode='floor')
    block_indicies = block_indicies.cpu().tolist()
    block_offsets = slot_mapping % block_size
    block_offsets = block_offsets.cpu().tolist()
    for i in range(num_tokens):
        block_idx = block_indicies[i]
        block_offset = block_offsets[i]
        k_cache[block_idx, block_offset, :, :] = key[i]
        v_cache[block_idx, block_offset, :, :] = value[i]

    return k_cache, v_cache
