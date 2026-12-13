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

"""Workloads for the jagged colwise fp8 scaling kernel.

Shapes/dtypes follow the MoE-training kernel benchmark in the PR
(``input_shapes = [(2**8, 4096), (2**12, 4096), (2**16, 4096)]``,
``n_groups_list = [4, 8, 16]``, ``high_precision_dtypes = [torch.bfloat16]``)
plus the unit-test shape (256 * 4 rows x 256 cols, 4 groups, fp32).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    rows: int          # logical dim-0 of the tensor handed to the kernel (groups along this dim)
    cols: int          # logical dim-1 (colwise scales are computed along this dim)
    n_groups: int
    dtype: torch.dtype = torch.bfloat16


# The benchmark builds `input_tensor` of shape (M, 4096), then passes
# `input_tensor.t()` -> shape (4096, M) to the colwise kernel, with the
# offsets partitioning the 4096 rows into n_groups groups.
FULL_WORKLOADS = [
    Workload("bf16_4096x256_g4", rows=4096, cols=256, n_groups=4),
    Workload("bf16_4096x256_g8", rows=4096, cols=256, n_groups=8),
    Workload("bf16_4096x256_g16", rows=4096, cols=256, n_groups=16),
    Workload("bf16_4096x4096_g4", rows=4096, cols=4096, n_groups=4),
    Workload("bf16_4096x4096_g8", rows=4096, cols=4096, n_groups=8),
    Workload("bf16_4096x4096_g16", rows=4096, cols=4096, n_groups=16),
    Workload("bf16_4096x65536_g4", rows=4096, cols=65536, n_groups=4),
    Workload("bf16_4096x65536_g8", rows=4096, cols=65536, n_groups=8),
    Workload("bf16_4096x65536_g16", rows=4096, cols=65536, n_groups=16),
    # unit-test shape (test_column_major_with_jagged_colwise_scales)
    Workload("fp32_1024x256_g4", rows=1024, cols=256, n_groups=4, dtype=torch.float32),
]

QUICK_WORKLOADS = [
    Workload("bf16_4096x256_g4", rows=4096, cols=256, n_groups=4),
    Workload("fp32_1024x256_g4", rows=1024, cols=256, n_groups=4, dtype=torch.float32),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    hp_tensor = torch.randn(
        workload.rows, workload.cols, dtype=workload.dtype, device=device
    )
    group_size = workload.rows // workload.n_groups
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
        "round_scales_to_power_of_2": True,
    }
