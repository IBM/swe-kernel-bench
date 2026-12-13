# Upstream legal notices.
# Copyright (c) 2024 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# End upstream legal notices.

"""Workloads for fused add + RMSNorm + FP8 (e4m3) quantization."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    hidden_size: int
    dtype: torch.dtype
    quant_scale: float
    eps: float = 1e-6


FULL_WORKLOADS = [
    Workload("b1_h1024_fp16_s1.0", batch_size=1, hidden_size=1024,
             dtype=torch.float16, quant_scale=1.0),
    Workload("b19_h3072_fp16_s0.01", batch_size=19, hidden_size=3072,
             dtype=torch.float16, quant_scale=0.01),
    Workload("b99_h4096_bf16_s1.0", batch_size=99, hidden_size=4096,
             dtype=torch.bfloat16, quant_scale=1.0),
    Workload("b989_h4096_fp16_s1.0", batch_size=989, hidden_size=4096,
             dtype=torch.float16, quant_scale=1.0),
    Workload("b989_h8192_bf16_s10.0", batch_size=989, hidden_size=8192,
             dtype=torch.bfloat16, quant_scale=10.0),
    Workload("b989_h16384_fp16_s1.0", batch_size=989, hidden_size=16384,
             dtype=torch.float16, quant_scale=1.0),
    Workload("b99_h500_fp16_s1.0", batch_size=99, hidden_size=500,
             dtype=torch.float16, quant_scale=1.0),
    Workload("b19_h111_bf16_s0.01", batch_size=19, hidden_size=111,
             dtype=torch.bfloat16, quant_scale=0.01),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[1],
    FULL_WORKLOADS[3],
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = workload.dtype
    x = torch.randn(workload.batch_size, workload.hidden_size, dtype=dtype, device=device)
    residual = torch.randn_like(x)
    weight = torch.randn(workload.hidden_size, dtype=dtype, device=device)
    output = torch.empty(
        workload.batch_size, workload.hidden_size, dtype=torch.float8_e4m3fn, device=device
    )
    return {
        "output": output,
        "input": x,
        "residual": residual,
        "weight": weight,
        "scale": workload.quant_scale,
        "eps": workload.eps,
    }
