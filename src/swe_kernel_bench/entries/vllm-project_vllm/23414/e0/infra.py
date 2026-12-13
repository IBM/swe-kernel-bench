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
    batch_size: int
    seq_len: int
    hidden_dim: int
    dtype: torch.dtype = torch.bfloat16


# Shapes from the PR's own benchmark (benchmarks/kernels/benchmark_polynorm.py):
# batch_size in {1, 4, 16, 64}, seq_len in {64..1024}, dim in {2048, 4096} with
# hidden_dim = dim * 4.
FULL_WORKLOADS = [
    Workload("bs1_seq64_h8192", batch_size=1, seq_len=64, hidden_dim=8192),
    Workload("bs1_seq1024_h8192", batch_size=1, seq_len=1024, hidden_dim=8192),
    Workload("bs4_seq128_h8192", batch_size=4, seq_len=128, hidden_dim=8192),
    Workload("bs4_seq1024_h8192", batch_size=4, seq_len=1024, hidden_dim=8192),
    Workload("bs16_seq512_h8192", batch_size=16, seq_len=512, hidden_dim=8192),
    Workload("bs64_seq256_h8192", batch_size=64, seq_len=256, hidden_dim=8192),
    Workload("bs1_seq256_h16384", batch_size=1, seq_len=256, hidden_dim=16384),
    Workload("bs4_seq512_h16384", batch_size=4, seq_len=512, hidden_dim=16384),
    Workload("bs16_seq1024_h16384", batch_size=16, seq_len=1024,
             hidden_dim=16384),
    Workload("bs64_seq512_h16384", batch_size=64, seq_len=512,
             hidden_dim=16384),
]

QUICK_WORKLOADS = [
    Workload("bs1_seq64_h8192", batch_size=1, seq_len=64, hidden_dim=8192),
    Workload("bs4_seq128_h8192", batch_size=4, seq_len=128, hidden_dim=8192),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Construction taken from the PR's benchmark (calculate_diff / benchmark):
    # x ~ N(0, 1), weight = ones(3), bias = ones(1), eps = 1e-6.
    x = torch.randn(
        workload.batch_size,
        workload.seq_len,
        workload.hidden_dim,
        dtype=workload.dtype,
        device=device,
    )
    weight = torch.ones(3, dtype=workload.dtype, device=device)
    bias = torch.ones(1, dtype=workload.dtype, device=device)
    return {"x": x, "weight": weight, "bias": bias, "eps": 1e-6}
