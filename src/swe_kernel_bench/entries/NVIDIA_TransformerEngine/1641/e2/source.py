# Upstream legal notices.
# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Cast a shard of a master weight into a 2D block-scaled FP8 buffer."""

import math

import torch

BLOCK_LEN = 128


def source_impl(*, master_weight, output_buffer, scale, h, w, start_offset, e5m2):
    fp8_dtype = torch.float8_e5m2 if e5m2 else torch.float8_e4m3fn
    length = master_weight.numel()
    end_offset = start_offset + length

    num_blocks_h = math.ceil(h / BLOCK_LEN)
    num_blocks_w = math.ceil(w / BLOCK_LEN)

    # Broadcast the (ceil(h/128), ceil(w/128)) block scales over the (h, w) logical tensor. The
    # scale tensor's inner dimension is padded to a multiple of 4, so only the leading
    # num_blocks_w columns are meaningful.
    block_scale = scale[:num_blocks_h, :num_blocks_w]
    full_scale = (
        block_scale.repeat_interleave(BLOCK_LEN, dim=0).repeat_interleave(BLOCK_LEN, dim=1)
    )[:h, :w]

    # Take the scales that correspond to the flattened shard [start_offset, end_offset).
    shard_scale = full_scale.reshape(-1)[start_offset:end_offset]

    scaled = master_weight.float() * shard_scale
    out_shard = output_buffer[start_offset:end_offset]
    out_shard.copy_(scaled.to(fp8_dtype).view(torch.uint8))

    return out_shard
