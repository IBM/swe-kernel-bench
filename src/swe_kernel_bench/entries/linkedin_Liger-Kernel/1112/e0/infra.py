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
    batch_size: int
    num_channels: int
    num_groups: int
    hidden_size: int
    dtype: torch.dtype = torch.float32
    eps: float = 1e-6


# Shapes from benchmark/scripts/benchmark_group_norm.py: M=128, H=512,
# channels_per_group=4, C in [2**5 .. 2**11], dtype=float32, eps=1e-6.
_BENCH = [
    Workload(
        f"bench_M128_C{c}_H512_cpg4",
        batch_size=128,
        num_channels=c,
        num_groups=c // 4,
        hidden_size=512,
    )
    for c in (2**5, 2**7, 2**9, 2**11)
]

# Shapes from test/transformers/test_group_norm.py parametrization.
_TESTS = [
    Workload("test_minimal_b1_c1_g1_h3", batch_size=1, num_channels=1, num_groups=1, hidden_size=3),
    Workload("test_group_eq_channel_b1_c32_g32_h4", batch_size=1, num_channels=32, num_groups=32, hidden_size=4),
    Workload("test_single_group_b16_c32_g1_h4096", batch_size=16, num_channels=32, num_groups=1, hidden_size=4096),
    Workload("test_nonaligned_b2_c63_g21_h2163", batch_size=2, num_channels=63, num_groups=21, hidden_size=2163),
    Workload("test_large_hidden_b16_c48_g12_h8192", batch_size=16, num_channels=48, num_groups=12, hidden_size=8192),
]

FULL_WORKLOADS = _BENCH + _TESTS

QUICK_WORKLOADS = [
    _BENCH[0],
    _TESTS[1],
    _TESTS[3],
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = workload.dtype
    # benchmark/scripts/benchmark_group_norm.py: x = torch.randn((M, C, H)).
    X = torch.randn(
        workload.batch_size,
        workload.num_channels,
        workload.hidden_size,
        dtype=dtype,
        device=device,
    )
    # Affine params come from nn.GroupNorm's default init (weight=1, bias=0) in
    # the benchmark; the test copies LigerGroupNorm's weight/bias, which are also
    # ones/zeros. Use randn so the affine stage is actually exercised.
    W = torch.randn(workload.num_channels, dtype=dtype, device=device)
    B = torch.randn(workload.num_channels, dtype=dtype, device=device)
    return {
        "X": X,
        "W": W,
        "B": B,
        "num_channels": workload.num_channels,
        "num_groups": workload.num_groups,
        "eps": workload.eps,
    }
