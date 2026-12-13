# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    m: int
    k: int
    global_scale_value: float
    block_size: int = 16


# Shapes and global-scale values from the PR's parametrized test / benchmark table.
FULL_WORKLOADS = [
    Workload("m1_k16_gs1.0", m=1, k=16, global_scale_value=1.0),
    Workload("m1_k4096_gs1.0", m=1, k=4096, global_scale_value=1.0),
    Workload("m8_k4096_gs0.5", m=8, k=4096, global_scale_value=0.5),
    Workload("m32_k8192_gs1.0", m=32, k=8192, global_scale_value=1.0),
    Workload("m33_k160_gs0.001", m=33, k=160, global_scale_value=0.001),
    Workload("m256_k512_gs1.0", m=256, k=512, global_scale_value=1.0),
    Workload("m1024_k1024_gs0.5", m=1024, k=1024, global_scale_value=0.5),
    Workload("m5120_k2048_gs0.001", m=5120, k=2048, global_scale_value=0.001),
    Workload("m2048_k4096_gs1.0", m=2048, k=4096, global_scale_value=1.0),
    Workload("m4096_k7168_gs0.001", m=4096, k=7168, global_scale_value=0.001),
    Workload("m8192_k8192_gs0.001", m=8192, k=8192, global_scale_value=0.001),
    Workload("m128_k16384_gs1.0", m=128, k=16384, global_scale_value=1.0),
]

QUICK_WORKLOADS = [
    Workload("m1_k16_gs1.0", m=1, k=16, global_scale_value=1.0),
    Workload("m256_k512_gs1.0", m=256, k=512, global_scale_value=1.0),
    Workload("m2048_k4096_gs1.0", m=2048, k=4096, global_scale_value=1.0),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    x = torch.randn(workload.m, workload.k, dtype=torch.bfloat16, device=device)
    global_scale = torch.tensor(
        workload.global_scale_value, dtype=torch.float32, device=device
    )
    return {
        "x": x,
        "global_scale": global_scale,
        "block_size": workload.block_size,
    }
