# Upstream legal notices.
# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Per-128x128-block amax of the in-shard part of a 2D master weight."""

import torch


def source_impl(*, master_weight, amax, h, w, start_offset, block_len):
    assert block_len == 128, "Currently only support block_len = 128"
    assert amax.dim() == 2, "amax must be a 2D tensor"
    assert amax.dtype == torch.float32, "amax must be a float tensor"
    assert master_weight.dtype in (torch.float32, torch.bfloat16)

    numel = h * w
    length = master_weight.numel()
    end_offset = start_offset + length
    assert start_offset < numel
    assert end_offset <= numel

    # Place the local shard into the logical (h, w) weight; elements outside the
    # shard do not contribute to the amax of their block.
    flat = torch.zeros(numel, dtype=torch.float32, device=master_weight.device)
    flat[start_offset:end_offset] = master_weight.reshape(-1).float()
    x = flat.reshape(h, w).abs()

    # Pad to a multiple of the tile length, then reduce over each tile.
    pad_h = (block_len - h % block_len) % block_len
    pad_w = (block_len - w % block_len) % block_len
    if pad_h != 0 or pad_w != 0:
        x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
    padded_h, padded_w = x.shape
    blocks_h = padded_h // block_len
    blocks_w = padded_w // block_len
    x_tiled = x.reshape(blocks_h, block_len, blocks_w, block_len)
    block_amax = (
        x_tiled.transpose(-3, -2).reshape(blocks_h, blocks_w, block_len * block_len).amax(dim=-1)
    )

    amax[:blocks_h, :blocks_w] = block_amax
    return amax
