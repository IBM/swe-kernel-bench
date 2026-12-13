# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workloads for the grouped dbias/dscales reduction."""

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class Workload:
    name: str
    num_groups: int
    hidden: int
    split_alignment: int
    dtype: torch.dtype


# Shapes follow tests/pytorch/test_fusible_ops.py::test_grouped_mlp
# (group_size=4, hidden_size=256, split_alignment=256 -> splits 0/256/512/768),
# covering the dtypes in that file's `_dtypes` list.
FULL_WORKLOADS = [
    Workload("g4_h256_a256_bf16", num_groups=4, hidden=256, split_alignment=256, dtype=torch.bfloat16),
    Workload("g4_h256_a256_fp16", num_groups=4, hidden=256, split_alignment=256, dtype=torch.float16),
    Workload("g4_h256_a256_fp32", num_groups=4, hidden=256, split_alignment=256, dtype=torch.float32),
]

QUICK_WORKLOADS = [
    Workload("g4_h256_a256_bf16", num_groups=4, hidden=256, split_alignment=256, dtype=torch.bfloat16),
]


def _split_sizes(workload: Workload) -> Tuple[int, ...]:
    # test_grouped_mlp builds `split_alignment * i for i in range(group_size)`
    # and shuffles; use a fixed rotation so both sides see identical shapes.
    sizes = [workload.split_alignment * i for i in range(workload.num_groups)]
    return tuple(sizes[1:] + sizes[:1])


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    split_sizes = _split_sizes(workload)
    total_tokens = sum(split_sizes)
    hidden = workload.hidden
    dtype = workload.dtype

    # Value ranges from test_grouped_mlp's make_reference_and_test_tensors calls:
    # grad output in [-0.25, 0.25], probs (scales) in [0, 1], bias in [-0.5, 0.5].
    dy = torch.empty(total_tokens, hidden, dtype=dtype, device=device).uniform_(-0.25, 0.25)
    scales = torch.empty(total_tokens, dtype=torch.float32, device=device).uniform_(0.0, 1.0)
    bias = torch.empty(workload.num_groups, hidden, dtype=dtype, device=device).uniform_(-0.5, 0.5)

    offsets = torch.zeros(workload.num_groups + 1, dtype=torch.int64, device=device)
    offsets[1:] = torch.tensor(split_sizes, dtype=torch.int64, device=device).cumsum(0)

    return {
        "dy": dy,
        "scales": scales,
        "bias": bias,
        "offsets": offsets,
        "split_sizes": split_sizes,
    }
