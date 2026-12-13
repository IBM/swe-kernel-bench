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
    BT: int
    hidden_size: int
    beta: bool
    dtype: torch.dtype = torch.bfloat16


# Shapes/dtypes from the PR's own benchmark harness:
#   x_name="hidden_size", x_values=[1024 * i for i in range(1, 17)],
#   extra_benchmark_configs=[{"BT": 4096, "dtype": torch.bfloat16, "beta": beta}]
#   for beta in [False, True]
FULL_WORKLOADS = [
    Workload(f"BT4096_H{1024 * i}_beta{beta}", BT=4096, hidden_size=1024 * i, beta=beta, dtype=torch.bfloat16)
    for beta in (True, False)
    for i in range(1, 17)
]

# Correctness shapes from test/transformers/test_dyt.py (B, T, hidden_size) in float32.
FULL_WORKLOADS += [
    Workload(f"BT{b * t}_H{h}_beta{beta}_fp32", BT=b * t, hidden_size=h, beta=beta, dtype=torch.float32)
    for beta in (True, False)
    for (b, t, h) in ((2, 8, 4096), (4, 16, 2048), (1, 1, 1023), (3, 7, 256))
]

QUICK_WORKLOADS = [
    Workload("BT4096_H1024_betaTrue", BT=4096, hidden_size=1024, beta=True, dtype=torch.bfloat16),
    Workload("BT4096_H8192_betaFalse", BT=4096, hidden_size=8192, beta=False, dtype=torch.bfloat16),
    Workload("BT16_H4096_betaTrue_fp32", BT=16, hidden_size=4096, beta=True, dtype=torch.float32),
    Workload("BT1_H1023_betaFalse_fp32", BT=1, hidden_size=1023, beta=False, dtype=torch.float32),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # test_dyt.py draws x, alpha, gamma, beta from randn at the module dtype;
    # the benchmark draws x with torch.randn(x_shape, dtype=dtype).
    x = torch.randn(workload.BT, workload.hidden_size, device=device, dtype=workload.dtype)
    alpha = torch.randn(1, device=device, dtype=workload.dtype)
    gamma = torch.randn(workload.hidden_size, device=device, dtype=workload.dtype)
    beta = torch.randn(workload.hidden_size, device=device, dtype=workload.dtype) if workload.beta else None
    # Pre-allocated zero bias for the beta-less workloads: the pre-PR kernel has no
    # HAVE_BETA branch and always adds a bias term, so it needs a real tensor. Built
    # once here (outside the timed call) rather than inside either implementation.
    beta_zeros = None if workload.beta else torch.zeros(workload.hidden_size, device=device, dtype=workload.dtype)
    return {"x": x, "alpha": alpha, "gamma": gamma, "beta": beta, "beta_zeros": beta_zeros}
