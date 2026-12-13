# Upstream legal notices.
# Copyright 2023-2024 SGLang Team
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

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    topk: int
    hidden_size: int
    routed_scaling_factor: float
    dtype: torch.dtype = torch.bfloat16


# Shapes follow benchmark/kernels/fused_moe_triton/benchmark_sum_scale.py:
# num_tokens in [2**0 .. 2**12], topk = 9, hidden_size = 4096, bfloat16,
# routed_scaling_factor = 0.3.
_NUM_TOKENS = [2**i for i in range(0, 13)]

FULL_WORKLOADS = [
    Workload(
        name=f"tokens{n}_topk9_hidden4096_bf16",
        num_tokens=n,
        topk=9,
        hidden_size=4096,
        routed_scaling_factor=0.3,
    )
    for n in _NUM_TOKENS
]

QUICK_WORKLOADS = [
    Workload(
        name="tokens64_topk9_hidden4096_bf16",
        num_tokens=64,
        topk=9,
        hidden_size=4096,
        routed_scaling_factor=0.3,
    ),
    Workload(
        name="tokens1024_topk9_hidden4096_bf16",
        num_tokens=1024,
        topk=9,
        hidden_size=4096,
        routed_scaling_factor=0.3,
    ),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    x = torch.randn(
        workload.num_tokens,
        workload.topk,
        workload.hidden_size,
        dtype=workload.dtype,
        device=device,
    )
    out = torch.empty(
        workload.num_tokens,
        workload.hidden_size,
        dtype=workload.dtype,
        device=device,
    )
    return {
        "x": x,
        "out": out,
        "routed_scaling_factor": workload.routed_scaling_factor,
    }
