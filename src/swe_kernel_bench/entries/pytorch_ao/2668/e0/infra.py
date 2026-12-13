# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# Upstream attribution: drisspg/transformer_nuggets.
#
# End upstream legal notices.

"""Workloads for the jagged rowwise fp8 scaling kernel.

Shapes/dtypes/offsets follow the PR's own kernel benchmark
(torchao/prototype/moe_training/benchmarks/benchmark_kernels.py): input shapes
(2**8, 4096), (2**12, 4096), (2**16, 4096), n_groups in {4, 8, 16},
high precision dtype bfloat16, groups divided evenly along the column
dimension with `offs = arange(group_size, group_size*n_groups+1, group_size)`.
The smaller (256, 1024) / n_groups=4 case mirrors the shape used by
test/prototype/moe_training/test_kernels.py::test_row_major_with_jagged_rowwise_scales
(m=256, k=256, n_groups=4).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    m: int
    k: int
    n_groups: int
    dtype: torch.dtype = torch.bfloat16
    round_scales_to_power_of_2: bool = True


FULL_WORKLOADS = [
    Workload("m256_k4096_g4", m=256, k=4096, n_groups=4),
    Workload("m256_k4096_g8", m=256, k=4096, n_groups=8),
    Workload("m256_k4096_g16", m=256, k=4096, n_groups=16),
    Workload("m4096_k4096_g4", m=4096, k=4096, n_groups=4),
    Workload("m4096_k4096_g8", m=4096, k=4096, n_groups=8),
    Workload("m4096_k4096_g16", m=4096, k=4096, n_groups=16),
    Workload("m65536_k4096_g4", m=65536, k=4096, n_groups=4),
    Workload("m65536_k4096_g8", m=65536, k=4096, n_groups=8),
    Workload("m65536_k4096_g16", m=65536, k=4096, n_groups=16),
    # test-sized case (m=256, k=256*4, n_groups=4)
    Workload("m256_k1024_g4", m=256, k=1024, n_groups=4),
]

QUICK_WORKLOADS = [
    Workload("m256_k1024_g4", m=256, k=1024, n_groups=4),
    Workload("m4096_k4096_g8", m=4096, k=4096, n_groups=8),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # row-major input with groups divided along the column dimension,
    # representing the left operand of grad_B = grad_output_t @ input.
    hp_tensor = torch.randn(workload.m, workload.k, dtype=workload.dtype, device=device)

    group_size = workload.k // workload.n_groups
    offsets = torch.arange(
        group_size,
        group_size * workload.n_groups + 1,
        group_size,
        device=device,
        dtype=torch.int32,
    )

    return {
        "hp_tensor": hp_tensor,
        "offsets": offsets,
        "output_dtype": torch.float8_e4m3fn,
        "round_scales_to_power_of_2": workload.round_scales_to_power_of_2,
    }
