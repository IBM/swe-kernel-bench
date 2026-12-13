# Upstream legal notices.
# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workloads for the FP8 block-scaling partial cast."""

from dataclasses import dataclass
import math

import torch

BLOCK_LEN = 128


def _round_up_to_nearest_multiple(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


@dataclass
class Workload:
    name: str
    h: int
    w: int
    # Shard of the flattened (h, w) weight owned by this rank: [start_offset, start_offset + len).
    start_offset: int
    length: int
    dtype: torch.dtype = torch.float32
    e5m2: bool = False


def _zero1_shards(shapes, world_size):
    """Shard boundaries produced by MiniZero_1 in the PR's distributed test.

    The weights are packed back-to-back into one flat buffer (padded to a multiple of the world
    size) and the buffer is split evenly across ranks, so a weight's local shard generally starts
    at an arbitrary offset in the middle of a row.
    """
    offsets = [0]
    for h, w in shapes:
        offsets.append(offsets[-1] + h * w)
    total = offsets[-1]
    if total % world_size != 0:
        total += world_size - total % world_size
    per_rank = total // world_size
    out = []
    for rank in range(world_size):
        rank_start = per_rank * rank
        rank_end = rank_start + per_rank
        for (h, w), offset in zip(shapes, offsets[:-1]):
            numel = h * w
            if offset >= rank_end or offset + numel <= rank_start:
                continue
            overlap_start = max(rank_start, offset)
            overlap_end = min(rank_end, offset + numel)
            out.append((rank, h, w, overlap_start - offset, overlap_end - overlap_start))
    return out


# The te.Linear stack exercised by tests/pytorch/distributed/run_cast_master_weights_to_fp8.py:
#   Linear(128, 256 + 16), Linear(256 + 16, 256 * 3), Linear(256 * 3, 128)
# whose weights have shape (out_features, in_features). test_cast_master_weights_to_fp8.py runs it
# under torchrun with 2 processes, so the ZeRO-1 shards below are exactly the ones the kernel sees.
_TEST_SHAPES = [(256 + 16, 128), (256 * 3, 256 + 16), (128, 256 * 3)]
_TEST_SHARDS = _zero1_shards(_TEST_SHAPES, 2)


def _from_shard(entry, dtype=torch.float32, e5m2=False, suffix=""):
    rank, h, w, start_offset, length = entry
    name = f"h{h}_w{w}_r{rank}of2_{'bf16' if dtype is torch.bfloat16 else 'fp32'}{suffix}"
    return Workload(name, h=h, w=w, start_offset=start_offset, length=length, dtype=dtype, e5m2=e5m2)


FULL_WORKLOADS = [_from_shard(e) for e in _TEST_SHARDS]
FULL_WORKLOADS += [
    # Same shards in bfloat16 master weights and with the E5M2 output format (the distributed test
    # uses Format.HYBRID, which pairs E4M3 and E5M2).
    _from_shard(_TEST_SHARDS[1], dtype=torch.bfloat16),
    _from_shard(_TEST_SHARDS[2], e5m2=True, suffix="_e5m2"),
    # 2D block-scaling shapes from tests/pytorch/test_float8blockwisetensor.py, sharded in half.
    # 256x512 is width-aligned (w % 128 == 0), exercising the kWidthAligned=true store_to path;
    # 250x500 is not, exercising the masked store_to_elts path.
    Workload("h256_w512_half", h=256, w=512, start_offset=256 * 512 // 2, length=256 * 512 // 2),
    Workload("h250_w500_half", h=250, w=500, start_offset=250 * 500 // 2, length=250 * 500 // 2),
    Workload("h256_w512_half_bf16", h=256, w=512, start_offset=256 * 512 // 2,
             length=256 * 512 // 2, dtype=torch.bfloat16),
    Workload("h250_w500_half_e5m2", h=250, w=500, start_offset=250 * 500 // 2,
             length=250 * 500 // 2, e5m2=True),
]

QUICK_WORKLOADS = [
    # The unaligned mid-row shard start the out-of-bounds store trick is written for.
    _from_shard(_TEST_SHARDS[2]),
    Workload("h250_w500_half", h=250, w=500, start_offset=250 * 500 // 2, length=250 * 500 // 2),
    Workload("h256_w512_half_bf16", h=256, w=512, start_offset=256 * 512 // 2,
             length=256 * 512 // 2, dtype=torch.bfloat16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    h, w = workload.h, workload.w
    length = workload.length

    # Master weights hold the high-precision values of the model weight shard. Values follow the
    # 2 * rand - 1 construction the blockwise-tensor quantize/dequantize tests use.
    master_weight = (2 * torch.rand(length, dtype=torch.float32, device=device) - 1).to(
        workload.dtype
    )

    # Scale layout matches Float8BlockQuantizer.get_scale_shape(shape, columnwise=False) for 2D
    # block scaling: (ceil(h/128), round_up_to_multiple_of_4(ceil(w/128))). The inner dimension is
    # padded, which is why the kernel takes explicit scale strides.
    num_blocks_h = math.ceil(h / BLOCK_LEN)
    num_blocks_w = math.ceil(w / BLOCK_LEN)
    scale_h = num_blocks_h
    scale_w = _round_up_to_nearest_multiple(num_blocks_w, 4)

    # Reproduce the PR's scale pipeline: fp8_block_scaling_compute_partial_amax reduces the max
    # absolute value of each 128x128 block, the amaxes are all-reduced with ReduceOp.MAX over the
    # data-parallel group (so each scale reflects the whole logical block, not just this rank's
    # shard), and multi_tensor_compute_scale_and_scale_inv turns them into
    # scale = max_fp8 / amax via compute_scale_from_amax. Deriving the scale from the real block
    # maxima is what keeps every scaled element inside the FP8 format's finite range, so the cast
    # is exactly defined rather than saturating.
    # The amax comes from the values the kernel actually reads, i.e. after the round to
    # workload.dtype, which is what fp8_block_scaling_compute_partial_amax sees.
    full_weight = torch.zeros(h * w, dtype=torch.float32, device=device)
    full_weight[workload.start_offset : workload.start_offset + length] = master_weight.float()
    blocks = torch.zeros(
        num_blocks_h * BLOCK_LEN, num_blocks_w * BLOCK_LEN, dtype=torch.float32, device=device
    )
    blocks[:h, :w] = full_weight.view(h, w)
    amax = (
        blocks.reshape(num_blocks_h, BLOCK_LEN, num_blocks_w, BLOCK_LEN)
        .abs()
        .amax(dim=(1, 3))
    )

    max_fp8 = 57344.0 if workload.e5m2 else 448.0
    scale = torch.ones(scale_h, scale_w, dtype=torch.float32, device=device)
    # compute_scale_from_amax leaves the scale at 1.0 for an all-zero (empty) block.
    nonzero = amax > 0
    scale[:num_blocks_h, :num_blocks_w] = torch.where(
        nonzero, max_fp8 / torch.where(nonzero, amax, torch.ones_like(amax)), torch.ones_like(amax)
    )
    scale = scale.contiguous()

    # The output is the model weight's full (h, w) rowwise uint8 buffer. Only the shard region is
    # defined after the cast; the rest is overwritten by the subsequent in-place all-gather.
    output_buffer = torch.zeros(h * w, dtype=torch.uint8, device=device)

    return {
        "master_weight": master_weight,
        "output_buffer": output_buffer,
        "scale": scale,
        "h": h,
        "w": w,
        "start_offset": workload.start_offset,
        "e5m2": workload.e5m2,
    }
