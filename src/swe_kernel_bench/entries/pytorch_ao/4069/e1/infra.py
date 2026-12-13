# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# End upstream legal notices.

"""Workloads for the jagged colwise FP8 quantization benchmark.

Shapes come from the PR's own benchmark
(benchmarks/prototype/moe_training/fp8_rowwise/bench_triton_fp8_per_group_colwise_scales_dual.py),
which mirrors the MoE backward pass where padded_grad_output (M, N1) and
padded_A (M, N2) are both quantized colwise using shared group offsets.
"""

import random
from dataclasses import dataclass
from typing import List

import torch


@dataclass
class Workload:
    name: str
    M: int  # total (padded) tokens -- rows shared by both tensors
    N1: int  # cols of tensor 1 (grad_output hidden dim)
    N2: int  # cols of tensor 2 (A hidden dim)
    n_groups: int  # num experts
    dtype: torch.dtype = torch.bfloat16


FULL_WORKLOADS: List[Workload] = [
    Workload("M16640_N2048_N2048_E64", M=16640, N1=2048, N2=2048, n_groups=64),
    Workload("M16640_N5120_N2048_E64", M=16640, N1=5120, N2=2048, n_groups=64),
    Workload("M16640_N5120_N5120_E64", M=16640, N1=5120, N2=5120, n_groups=64),
    Workload("M16640_N8192_N2048_E64", M=16640, N1=8192, N2=2048, n_groups=64),
    Workload("M16640_N2048_N2048_E128", M=16640, N1=2048, N2=2048, n_groups=128),
    Workload("M16640_N5120_N2048_E128", M=16640, N1=5120, N2=2048, n_groups=128),
    Workload("M16640_N5120_N5120_E128", M=16640, N1=5120, N2=5120, n_groups=128),
    Workload("M32768_N5120_N5120_E128", M=32768, N1=5120, N2=5120, n_groups=128),
]

QUICK_WORKLOADS: List[Workload] = [
    Workload("M16640_N2048_N2048_E64", M=16640, N1=2048, N2=2048, n_groups=64),
    Workload("M16640_N5120_N2048_E128", M=16640, N1=5120, N2=2048, n_groups=128),
]


def _generate_jagged_offs(E, M, multiple_of=16, dtype=torch.int32, device="cuda"):
    """Random sorted group end offsets, all multiples of `multiple_of`, last == M."""
    if M % multiple_of != 0:
        raise ValueError(f"M must be divisible by {multiple_of}")
    possible_values = [i for i in range(multiple_of, M + 1, multiple_of)]
    if E > len(possible_values):
        raise ValueError("E cannot be larger than the number of possible values")
    selected_values = torch.tensor(random.sample(possible_values[:-1], E - 1))
    selected_values = torch.cat((selected_values, torch.tensor([M])))
    selected_values, _ = torch.sort(selected_values)
    return selected_values.to(dtype).to(device)


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    offs = _generate_jagged_offs(
        workload.n_groups, workload.M, multiple_of=16, device=device
    )
    hp_tensor_1 = torch.randn(
        workload.M, workload.N1, dtype=workload.dtype, device=device
    )
    hp_tensor_2 = torch.randn(
        workload.M, workload.N2, dtype=workload.dtype, device=device
    )
    return {
        "hp_tensor_1": hp_tensor_1,
        "hp_tensor_2": hp_tensor_2,
        "offsets": offs,
        "output_dtype": torch.float8_e4m3fn,
        "round_scales_to_power_of_2": True,
    }
