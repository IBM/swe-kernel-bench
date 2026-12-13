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

"""Workloads for per-group ("jagged") rowwise float8 quantization.

Shapes / dtypes / group counts follow the PR's own benchmark
(torchao/prototype/scaled_grouped_mm/kernels/benchmark.py: input_shapes
[(2**8, 4096), (2**12, 4096), (2**16, 4096)], n_groups [4, 8, 16], bfloat16,
round_scales_to_power_of_2=True) and its unit test
(kernels/test_jagged_float8_scales.py: m=k=256, n_groups=4, float32 input,
round_scales_to_power_of_2 both True and False).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    M: int
    K: int  # total number of columns (all groups)
    n_groups: int
    high_precision_dtype: torch.dtype = torch.bfloat16
    round_scales_to_power_of_2: bool = True


FULL_WORKLOADS = [
    # PR unit test config: float32, square-ish per-group blocks.
    Workload("test_m256_k1024_g4_fp32_pow2", M=256, K=256 * 4, n_groups=4,
             high_precision_dtype=torch.float32, round_scales_to_power_of_2=True),
    Workload("test_m256_k1024_g4_fp32_nopow2", M=256, K=256 * 4, n_groups=4,
             high_precision_dtype=torch.float32, round_scales_to_power_of_2=False),
    # PR benchmark configs: bfloat16, 4096 columns, n_groups in {4, 8, 16}.
    Workload("bench_m256_k4096_g4", M=2**8, K=4096, n_groups=4),
    Workload("bench_m256_k4096_g8", M=2**8, K=4096, n_groups=8),
    Workload("bench_m256_k4096_g16", M=2**8, K=4096, n_groups=16),
    Workload("bench_m4096_k4096_g4", M=2**12, K=4096, n_groups=4),
    Workload("bench_m4096_k4096_g8", M=2**12, K=4096, n_groups=8),
    Workload("bench_m4096_k4096_g16", M=2**12, K=4096, n_groups=16),
    Workload("bench_m65536_k4096_g4", M=2**16, K=4096, n_groups=4),
    Workload("bench_m65536_k4096_g8", M=2**16, K=4096, n_groups=8),
    Workload("bench_m65536_k4096_g16", M=2**16, K=4096, n_groups=16),
]

QUICK_WORKLOADS = [
    Workload("test_m256_k1024_g4_fp32_pow2", M=256, K=256 * 4, n_groups=4,
             high_precision_dtype=torch.float32, round_scales_to_power_of_2=True),
    Workload("bench_m4096_k4096_g8", M=2**12, K=4096, n_groups=8),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # row-major high precision tensor, groups divided along the column dimension
    hp_tensor = torch.randn(
        workload.M,
        workload.K,
        dtype=workload.high_precision_dtype,
        device=device,
    )

    # offsets give the end column index of each group (equal-sized groups)
    group_size = workload.K // workload.n_groups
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
