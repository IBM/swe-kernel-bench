# Upstream legal notices.
# Copyright 2024 LinkedIn Corporation
# All Rights Reserved.
# Redistribution and use in source and binary forms, with or
# without modification, are permitted provided that the following
# conditions are met:
# 1. Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above
# copyright notice, this list of conditions and the following
# disclaimer in the documentation and/or other materials provided
# with the distribution.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# End upstream legal notices.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    M: int
    N: int
    dtype: torch.dtype


# Shapes from the PR's own benchmark harness
# (benchmark/scripts/benchmark_relu_squared.py: M=4096, dtype=bfloat16,
#  hidden size N in [128, 256, 512, 1024, 2048, 4096, 8192, 16384])
# plus the PR's unit-test shapes flattened to 2D rows x hidden
# (test/transformers/test_relu_squared.py: (2, 8, 4096), (4, 16, 2048),
#  (1, 1, 1023), (3, 7, 256), (2, 8), (1, 4096); float32 and bfloat16).
FULL_WORKLOADS = [
    Workload("bench_M4096_N128_bf16", M=4096, N=128, dtype=torch.bfloat16),
    Workload("bench_M4096_N512_bf16", M=4096, N=512, dtype=torch.bfloat16),
    Workload("bench_M4096_N2048_bf16", M=4096, N=2048, dtype=torch.bfloat16),
    Workload("bench_M4096_N4096_bf16", M=4096, N=4096, dtype=torch.bfloat16),
    Workload("bench_M4096_N8192_bf16", M=4096, N=8192, dtype=torch.bfloat16),
    Workload("bench_M4096_N16384_bf16", M=4096, N=16384, dtype=torch.bfloat16),
    Workload("test_2x8x4096_fp32", M=16, N=4096, dtype=torch.float32),
    Workload("test_4x16x2048_bf16", M=64, N=2048, dtype=torch.bfloat16),
    Workload("test_1x1x1023_fp32", M=1, N=1023, dtype=torch.float32),
    Workload("test_3x7x256_bf16", M=21, N=256, dtype=torch.bfloat16),
    Workload("test_2x8_fp32", M=2, N=8, dtype=torch.float32),
]

QUICK_WORKLOADS = [
    Workload("bench_M4096_N4096_bf16", M=4096, N=4096, dtype=torch.bfloat16),
    Workload("test_1x1x1023_fp32", M=1, N=1023, dtype=torch.float32),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # The PR's benchmark and tests both build inputs with torch.randn of the
    # given dtype and an independent torch.randn_like upstream gradient.
    x = torch.randn(workload.M, workload.N, dtype=workload.dtype, device=device)
    grad_output = torch.randn_like(x)
    return {"x": x, "grad_output": grad_output}
