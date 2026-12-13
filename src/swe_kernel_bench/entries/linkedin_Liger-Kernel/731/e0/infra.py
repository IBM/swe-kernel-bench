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

"""Workloads for the RMSNorm forward row-blocking benchmark.

Shapes follow linkedin/Liger-Kernel PR #731: the new block kernel is dispatched for
small hidden sizes (BLOCK_SIZE <= 256, i.e. head_dim of 64/128/256 as used by qk-norm)
and a large number of rows (n_rows >= 4096*8 = 32768). The PR's forward/backward plots
sweep `bsh` (= n_rows) from a few thousand up to ~262144 for head_dim 64, 128 and 256.
dtype/eps follow benchmark/scripts/benchmark_rms_norm.py (bfloat16, eps=1e-6) and the
`llama` casting mode is LigerRMSNorm's default.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    n_rows: int
    hidden_size: int
    dtype: torch.dtype = torch.bfloat16
    eps: float = 1e-6
    offset: float = 0.0
    casting_mode: str = "llama"


FULL_WORKLOADS = [
    # head_dim = 64 (qk norm), n_rows sweep from the dispatch threshold up to the plot max
    Workload("rows32768_h64", n_rows=32768, hidden_size=64),
    Workload("rows131072_h64", n_rows=131072, hidden_size=64),
    Workload("rows262144_h64", n_rows=262144, hidden_size=64),
    # head_dim = 128
    Workload("rows65536_h128", n_rows=65536, hidden_size=128),
    Workload("rows262144_h128", n_rows=262144, hidden_size=128),
    # head_dim = 256 (largest hidden size the block kernel is dispatched for)
    Workload("rows65536_h256", n_rows=65536, hidden_size=256),
    Workload("rows262144_h256", n_rows=262144, hidden_size=256),
]

QUICK_WORKLOADS = [
    Workload("rows32768_h64", n_rows=32768, hidden_size=64),
    Workload("rows262144_h256", n_rows=262144, hidden_size=256),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    x = torch.randn(workload.n_rows, workload.hidden_size, dtype=workload.dtype, device=device)
    weight = torch.ones(workload.hidden_size, dtype=workload.dtype, device=device)
    return {
        "x": x,
        "weight": weight,
        "eps": workload.eps,
        "offset": workload.offset,
        "casting_mode": workload.casting_mode,
    }
