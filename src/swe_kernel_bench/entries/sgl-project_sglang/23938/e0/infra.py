# Upstream legal notices.
# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# End upstream legal notices.

"""Workloads and input generation for the chunked GroupNorm-SiLU apply stage."""

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import triton

# Launch geometry constants of the chunked GroupNorm-SiLU path.
_BLOCK_SIZE = 4096
_BLOCKS_PER_PROGRAM = 2
_CHUNK_SIZE = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM


@dataclass
class Workload:
    name: str
    shape: Tuple[int, ...] = ()
    num_groups: int = 32
    dtype: torch.dtype = torch.bfloat16
    eps: float = 1e-5


# Shapes/dtypes come from the PR's own benchmark and unit test for this kernel:
#   CASES = [..., Case("hunyuan_video_large", (1, 128, 20, 256, 256), 32)]
#   LARGE_TILE_CASE = ((1, 128, 20, 256, 256), 32)
# with the benchmark's default dtype list `--dtypes bf16,fp16`.  The PR reports
# the apply stage on 1x128x20x256x256 BF16 (H200).  The benchmark's other cases
# (token_2d, image_2d, video_3d_small, threshold_3d) do not satisfy the new
# kernel's dispatch guard (spatial_size % 8192 == 0 and chunks_per_row >= 64),
# so they are not workloads for this kernel.
FULL_WORKLOADS = [
    Workload(
        "hunyuan_video_large_bf16",
        shape=(1, 128, 20, 256, 256),
        num_groups=32,
        dtype=torch.bfloat16,
    ),
    Workload(
        "hunyuan_video_large_fp16",
        shape=(1, 128, 20, 256, 256),
        num_groups=32,
        dtype=torch.float16,
    ),
]

QUICK_WORKLOADS = [
    Workload(
        "hunyuan_video_large_bf16",
        shape=(1, 128, 20, 256, 256),
        num_groups=32,
        dtype=torch.bfloat16,
    ),
]


def _geometry(workload: Workload):
    shape = workload.shape
    batch_size, channels = shape[0], shape[1]
    spatial_size = math.prod(shape[2:]) if len(shape) > 2 else 1
    channels_per_group = channels // workload.num_groups
    group_size = channels_per_group * spatial_size
    rows = batch_size * workload.num_groups
    chunks_per_row = triton.cdiv(group_size, _CHUNK_SIZE)
    return (
        batch_size,
        channels,
        spatial_size,
        channels_per_group,
        group_size,
        rows,
        chunks_per_row,
    )


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    (
        batch_size,
        channels,
        spatial_size,
        channels_per_group,
        group_size,
        rows,
        chunks_per_row,
    ) = _geometry(workload)

    dtype = workload.dtype
    # Same construction as the PR's benchmark/test: standard normal input,
    # weight and bias.
    x = torch.randn(workload.shape, device=device, dtype=dtype)
    weight = torch.randn(channels, device=device, dtype=dtype)
    bias = torch.randn(channels, device=device, dtype=dtype)

    # The mean/rstd statistics buffer produced by the (untimed) statistics
    # kernels of the chunked path: stats[row] = (mean, rstd) per
    # (batch, group) row.
    grouped = x.reshape(batch_size, workload.num_groups, group_size).to(torch.float32)
    mean = grouped.mean(dim=-1)
    var = grouped.var(dim=-1, unbiased=False)
    rstd = torch.rsqrt(var + workload.eps)
    stats = torch.stack((mean, rstd), dim=-1).reshape(rows, 2).contiguous()

    return {
        "x": x.contiguous(),
        "weight": weight,
        "bias": bias,
        "stats": stats,
        "num_groups": workload.num_groups,
    }
