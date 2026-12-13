# Upstream legal notices.
# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workloads for the masked per-128x128-block partial amax of a sharded master weight."""

import math
from dataclasses import dataclass

import torch

BLOCK_LEN = 128


def _round_up_to_nearest_multiple(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


@dataclass
class Workload:
    name: str
    h: int              # logical rows of the full model weight
    w: int              # logical cols of the full model weight
    start_offset: int   # start of the local shard inside the flattened weight
    length: int         # number of elements of this weight held by the local rank
    dtype: torch.dtype  # master weight dtype (model params_dtype)


# The distributed test the PR extends builds
#   nn.Sequential(te.Linear(128, 256 + 16), te.Linear(256 + 16, 256 * 3),
#                 te.Linear(256 * 3, 128))
# with params_dtype=torch.bfloat16, i.e. weights of logical shape
#   (272, 128), (768, 272), (128, 768)
# and shards them with MiniZero_1 over a DP group of world_size = 2 (NUM_PROCS = 2):
# all three weights are concatenated into one global buffer with cumulative offsets
#   [0, 34816, 243712, 342016]
# (already a multiple of 2, so no padding), each rank owns half of it
#   rank 0 -> [0, 171008), rank 1 -> [171008, 342016)
# and each weight is intersected with the rank's slice.  The four nonempty
# (weight, rank) intersections that result are the workloads below.
FULL_WORKLOADS = [
    # rank 0: whole first weight, then the first 136192 elements of the second
    Workload("h272_w128_off0_len34816_bf16", h=256 + 16, w=128,
             start_offset=0, length=34816, dtype=torch.bfloat16),
    Workload("h768_w272_off0_len136192_bf16", h=256 * 3, w=256 + 16,
             start_offset=0, length=136192, dtype=torch.bfloat16),
    # rank 1: tail of the second weight, then the whole third weight
    Workload("h768_w272_off136192_len72704_bf16", h=256 * 3, w=256 + 16,
             start_offset=136192, length=72704, dtype=torch.bfloat16),
    Workload("h128_w768_off0_len98304_bf16", h=128, w=256 * 3,
             start_offset=0, length=98304, dtype=torch.bfloat16),
    # same sharding, fp32 master weight (the kernel's other supported input dtype)
    Workload("h768_w272_off136192_len72704_fp32", h=256 * 3, w=256 + 16,
             start_offset=136192, length=72704, dtype=torch.float32),
]

QUICK_WORKLOADS = [
    Workload("h272_w128_off0_len34816_bf16", h=256 + 16, w=128,
             start_offset=0, length=34816, dtype=torch.bfloat16),
    Workload("h768_w272_off136192_len72704_bf16", h=256 * 3, w=256 + 16,
             start_offset=136192, length=72704, dtype=torch.bfloat16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    h, w = workload.h, workload.w
    numel = h * w
    start_offset = workload.start_offset
    end_offset = start_offset + workload.length

    # TE Linear default init: torch.nn.init.normal_(mean=0.0, std=0.023);
    # the master weight is the local shard of that flat weight, cast to the
    # model weight dtype.
    full = (torch.randn(numel, device=device, dtype=torch.float32) * 0.023).to(workload.dtype)
    master_weight = full[start_offset:end_offset].contiguous()

    # amax is a 2D view of a slice of a larger packed amax buffer, with the inner
    # dimension padded up to a multiple of 4 (Float8BlockQuantizer.get_scale_shape).
    blocks_h = math.ceil(h / BLOCK_LEN)
    blocks_w = math.ceil(w / BLOCK_LEN)
    inner = _round_up_to_nearest_multiple(blocks_w, 4)
    packed_amaxes = torch.zeros(blocks_h * inner + 7, dtype=torch.float32, device=device)
    amax = packed_amaxes[3 : 3 + blocks_h * inner].view(blocks_h, inner)[:, :blocks_w]

    return {
        "master_weight": master_weight,
        "amax": amax,
        "h": h,
        "w": w,
        "start_offset": start_offset,
        "block_len": BLOCK_LEN,
    }
