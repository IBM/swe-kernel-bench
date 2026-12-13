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

"""Workloads for the DyT backward benchmark.

Two grounded shape families, both in float32:

* the pre-PR benchmark sweep (benchmark/scripts/benchmark_dyt.py@6506eb4:
  ``x_name="BT"``, ``x_values=[2**i for i in range(10, 15)]``,
  ``extra_benchmark_configs=[{"hidden_size": 4096, "dtype": torch.float32}]``), i.e.
  N=4096 with M = 1024, 2048, 4096, 8192, 16384;
* the post-PR benchmark's hidden-size sweep (benchmark/scripts/benchmark_dyt.py@pr-673:
  ``x_name="hidden_size"``, ``x_values=[1024 * i for i in range(1, 17)]`` at
  ``BT=4096``), which is the regime where the two kernels differ structurally --
  the pre-PR kernel must fit a whole row in one BLOCK_SIZE from calculate_settings
  while the post-PR kernel caps BLOCK_N at 1024 and tiles the feature dim.

float32 is used throughout: it is the dtype the pre-PR benchmark timed and the only
dtype the PR's correctness test (test/transformers/test_dyt.py) parametrizes. It is
also the dtype under which the two launchers produce the same dx dtype -- the pre-PR
launcher allocates ``dx`` as ``torch.empty_like(x, dtype=torch.float32)`` while the
PR's allocates ``torch.empty_like(dy)``, so a bfloat16 workload would compare a
float32 dx against a bfloat16 dx (a different output contract on each side).
Neither launcher is modified to hide that, so bfloat16 is simply not benchmarked.

The small correctness shapes from the PR's test suite are kept only in
QUICK_WORKLOADS, where they check the masked / non-power-of-2 feature-dim paths.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    M: int  # flattened row count (BT, i.e. B*T)
    N: int  # hidden_size / feature dimension
    dtype: torch.dtype = torch.float32


FULL_WORKLOADS = [
    # Pre-PR benchmark sweep: hidden_size=4096, float32, BT = 2**10 .. 2**14.
    Workload("BT1024_hidden4096", M=1024, N=4096),
    Workload("BT2048_hidden4096", M=2048, N=4096),
    Workload("BT4096_hidden4096", M=4096, N=4096),
    Workload("BT8192_hidden4096", M=8192, N=4096),
    Workload("BT16384_hidden4096", M=16384, N=4096),
    # Post-PR benchmark's hidden-size sweep at BT=4096 (subset of 1024*i, i=1..16).
    Workload("BT4096_hidden1024", M=4096, N=1024),
    Workload("BT4096_hidden2048", M=4096, N=2048),
    Workload("BT4096_hidden8192", M=4096, N=8192),
    Workload("BT4096_hidden16384", M=4096, N=16384),
]

# Correctness-checked subset: one full-size timing shape from the pre-PR sweep plus
# the PR test's odd feature dim (1023, exercising the column mask) and its small
# prime batch/seq shape.
QUICK_WORKLOADS = [
    Workload("BT4096_hidden4096", M=4096, N=4096),
    Workload("B1_T1_hidden1023", M=1 * 1, N=1023),
    Workload("B3_T7_hidden256", M=3 * 7, N=256),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    """Build backward-pass inputs.

    The PR's test draws x, alpha, gamma and beta from torch.randn (alpha is a
    single element, gamma/beta are per-feature) and the incoming gradient dy from
    torch.randn_like, which is what is reproduced here. All tensors are contiguous:
    both launchers assert contiguity of their inputs.
    """
    dtype = workload.dtype
    x = torch.randn(workload.M, workload.N, device=device, dtype=dtype)
    dy = torch.randn_like(x)
    alpha = torch.randn(1, device=device, dtype=dtype)
    gamma = torch.randn(workload.N, device=device, dtype=dtype)
    beta = torch.randn(workload.N, device=device, dtype=dtype)
    return {"dy": dy, "x": x, "alpha": alpha, "gamma": gamma, "beta": beta}
