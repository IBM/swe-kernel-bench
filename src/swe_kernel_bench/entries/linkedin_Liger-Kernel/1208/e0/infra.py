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

"""Workload definitions for the DyT (Dynamic Tanh) fused forward kernel.

Shapes follow benchmark/scripts/benchmark_dyt.py in its ``model_config`` sweep
mode (BT = 2048 rows, hidden sizes taken from the benchmark model registry:
2048, 3584, 4096, 5120, 7168, 8192; bf16) plus the shapes exercised by
test/transformers/test_dyt.py (fp32, (B, T, hidden) = (2, 8, 4096),
(4, 16, 2048), (1, 1, 1023), (3, 7, 256)).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    BT: int
    hidden_size: int
    dtype: torch.dtype = torch.bfloat16
    beta: bool = True


FULL_WORKLOADS = [
    # benchmark_dyt.py --sweep-mode model_config (BT=2048, bf16), beta=True
    Workload("deepseek_v2_lite_h2048_bf16_beta", BT=2048, hidden_size=2048),
    Workload("qwen2.5_7b_h3584_bf16_beta", BT=2048, hidden_size=3584),
    Workload("llama_3_8b_h4096_bf16_beta", BT=2048, hidden_size=4096),
    Workload("qwen2.5_14b_h5120_bf16_beta", BT=2048, hidden_size=5120),
    Workload("deepseek_v3_h7168_bf16_beta", BT=2048, hidden_size=7168),
    Workload("qwen2.5_72b_h8192_bf16_beta", BT=2048, hidden_size=8192),
    # same sweep with beta=False
    Workload("llama_3_8b_h4096_bf16_nobeta", BT=2048, hidden_size=4096, beta=False),
    Workload("qwen2.5_72b_h8192_bf16_nobeta", BT=2048, hidden_size=8192, beta=False),
    # test/transformers/test_dyt.py correctness shapes (fp32)
    Workload("test_B2_T8_h4096_fp32_beta", BT=2 * 8, hidden_size=4096, dtype=torch.float32),
    Workload("test_B4_T16_h2048_fp32_beta", BT=4 * 16, hidden_size=2048, dtype=torch.float32),
    Workload("test_B1_T1_h1023_fp32_beta", BT=1, hidden_size=1023, dtype=torch.float32),
    Workload("test_B3_T7_h256_fp32_nobeta", BT=3 * 7, hidden_size=256, dtype=torch.float32, beta=False),
]

QUICK_WORKLOADS = [
    Workload("llama_3_8b_h4096_bf16_beta", BT=2048, hidden_size=4096),
    Workload("test_B4_T16_h2048_fp32_beta", BT=4 * 16, hidden_size=2048, dtype=torch.float32),
    Workload("test_B3_T7_h256_fp32_nobeta", BT=3 * 7, hidden_size=256, dtype=torch.float32, beta=False),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # test_dyt.py builds the activation with torch.randn and draws the DyT
    # parameters (scalar alpha, per-channel gamma, per-channel beta) from
    # torch.randn as well.
    x = torch.randn(workload.BT, workload.hidden_size, device=device, dtype=workload.dtype)
    alpha = torch.randn(1, device=device, dtype=workload.dtype)
    gamma = torch.randn(workload.hidden_size, device=device, dtype=workload.dtype)
    beta = torch.randn(workload.hidden_size, device=device, dtype=workload.dtype) if workload.beta else None
    return {"x": x, "alpha": alpha, "gamma": gamma, "beta": beta}
