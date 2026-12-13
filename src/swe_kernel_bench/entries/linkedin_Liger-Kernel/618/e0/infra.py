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

"""Workloads for the Dynamic Tanh (DyT) op.

Shapes/dtypes follow the DyT benchmark configuration (BT = 2**10..2**14,
hidden_size = 4096, dtype = float32) plus a couple of the smaller
correctness-test shapes.

Two operation modes are exposed: "forward" (the fused forward only) and "full"
(forward followed by the backward pass over the same graph). The whole
implementation call is timed, so a backward-only mode -- which requires the
forward graph to be built before timing starts -- cannot be represented here
and is left out rather than approximated by a second forward+backward mode.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    BT: int
    hidden_size: int
    mode: str  # "forward" | "full"
    dtype: torch.dtype = torch.float32
    init_alpha: float = 0.5


def _sweep(mode: str):
    # BT sweep from the benchmark script: [2**i for i in range(10, 15)]
    return [
        Workload(f"BT{bt}_H4096_{mode}", BT=bt, hidden_size=4096, mode=mode)
        for bt in (1024, 2048, 4096, 8192, 16384)
    ]


FULL_WORKLOADS = (
    _sweep("forward")
    + _sweep("full")
    + [
        # correctness-test shapes: (B, T, hidden_size) flattened to (B*T, C)
        Workload("BT16_H4096_full", BT=2 * 8, hidden_size=4096, mode="full"),
        Workload("BT21_H256_full", BT=3 * 7, hidden_size=256, mode="full"),
    ]
)

QUICK_WORKLOADS = [
    Workload("BT1024_H4096_forward", BT=1024, hidden_size=4096, mode="forward"),
    Workload("BT2048_H4096_full", BT=2048, hidden_size=4096, mode="full"),
    Workload("BT21_H256_full", BT=3 * 7, hidden_size=256, mode="full"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = workload.dtype
    hidden_size = workload.hidden_size

    # Benchmark input: x = torch.randn((BT, hidden_size)), dy = torch.randn_like(x).
    x = torch.randn(workload.BT, hidden_size, device=device, dtype=dtype)
    dy = torch.randn_like(x)

    # Parameter initialization follows the DyT module definition:
    # alpha = ones(1) * init_alpha, gamma = ones(hidden_size), beta = zeros(hidden_size).
    alpha = torch.ones(1, device=device, dtype=dtype) * workload.init_alpha
    gamma = torch.ones(hidden_size, device=device, dtype=dtype)
    beta = torch.zeros(hidden_size, device=device, dtype=dtype)

    return {
        "x": x,
        "alpha": alpha,
        "gamma": gamma,
        "beta": beta,
        "dy": dy,
        "mode": workload.mode,
    }
