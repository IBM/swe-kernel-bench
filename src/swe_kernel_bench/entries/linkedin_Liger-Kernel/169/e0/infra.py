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

"""Workloads for the fused LayerNorm forward+backward benchmark.

Shapes/dtypes follow the PR's own benchmark (M=4096, N=2**i for i in 10..15, float32,
eps=1e-6) and its correctness test ((batch_size, seq_len, hidden_size) in float32).
Tensors are built the same way the benchmark builds them: x = torch.randn(x_shape),
dy = torch.randn_like(x), weight/bias from LigerLayerNorm's init (ones / zeros).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    M: int
    N: int
    dtype: torch.dtype = torch.float32
    eps: float = 1e-6


FULL_WORKLOADS = [
    # benchmark/benchmark_layer_norm.py: M=4096, N=2**i for i in range(10, 15), fp32
    Workload("M4096_N1024", M=4096, N=1024),
    Workload("M4096_N2048", M=4096, N=2048),
    Workload("M4096_N4096", M=4096, N=4096),
    Workload("M4096_N8192", M=4096, N=8192),
    Workload("M4096_N16384", M=4096, N=16384),
    # test/transformers/test_layer_norm.py shapes, flattened to (batch*seq, hidden)
    Workload("M64_N512", M=64, N=512),
    Workload("M256_N256", M=256, N=256),
]

QUICK_WORKLOADS = [
    Workload("M64_N512", M=64, N=512),
    Workload("M4096_N1024", M=4096, N=1024),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    M, N, dtype = workload.M, workload.N, workload.dtype

    # benchmark: x = torch.randn(x_shape, dtype=dtype, device="cuda"); dy = torch.randn_like(x)
    x = torch.randn(M, N, dtype=dtype, device=device)
    dy = torch.randn_like(x)

    # LigerLayerNorm.__init__ with default init_fn="ones", bias=False
    weight = torch.ones(N, dtype=dtype, device=device)
    bias = torch.zeros(N, dtype=dtype, device=device)

    return {"x": x, "weight": weight, "bias": bias, "dy": dy, "eps": workload.eps}
