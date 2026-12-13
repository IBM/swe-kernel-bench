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

"""Workloads for RMSNorm + FP8 per-tensor quantization.

Shapes, dtypes, scales and the tensor construction follow tests/utils/test_norm.py
(`test_norm_quant`): batch_size in {1, 19, 99, 989}, hidden_size in
{111, 500, 1024, 3072, 3584, 4096, 8192, 16384}, dtype in {float16, bfloat16},
quant_scale in {0.01, 1.0, 10.0}, inputs/weights drawn from torch.randn.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    hidden_size: int
    dtype: str
    quant_scale: float


FULL_WORKLOADS = [
    Workload("bs19_h1024_fp16_s1.0", batch_size=19, hidden_size=1024, dtype="float16", quant_scale=1.0),
    Workload("bs99_h3072_fp16_s0.01", batch_size=99, hidden_size=3072, dtype="float16", quant_scale=0.01),
    Workload("bs99_h4096_bf16_s1.0", batch_size=99, hidden_size=4096, dtype="bfloat16", quant_scale=1.0),
    Workload("bs989_h4096_fp16_s1.0", batch_size=989, hidden_size=4096, dtype="float16", quant_scale=1.0),
    Workload("bs989_h4096_bf16_s0.01", batch_size=989, hidden_size=4096, dtype="bfloat16", quant_scale=0.01),
    Workload("bs989_h8192_bf16_s10.0", batch_size=989, hidden_size=8192, dtype="bfloat16", quant_scale=10.0),
    Workload("bs989_h16384_fp16_s1.0", batch_size=989, hidden_size=16384, dtype="float16", quant_scale=1.0),
    Workload("bs19_h111_fp16_s1.0", batch_size=19, hidden_size=111, dtype="float16", quant_scale=1.0),
    Workload("bs1_h3584_bf16_s0.01", batch_size=1, hidden_size=3584, dtype="bfloat16", quant_scale=0.01),
]

QUICK_WORKLOADS = [
    Workload("bs19_h1024_fp16_s1.0", batch_size=19, hidden_size=1024, dtype="float16", quant_scale=1.0),
    Workload("bs989_h4096_bf16_s0.01", batch_size=989, hidden_size=4096, dtype="bfloat16", quant_scale=0.01),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = getattr(torch, workload.dtype)
    x = torch.randn(workload.batch_size, workload.hidden_size, device=device).to(dtype)
    w = torch.randn(workload.hidden_size, device=device).to(dtype)
    return {
        "input": x,
        "weight": w,
        "scale": workload.quant_scale,
        "eps": 1e-6,
    }
