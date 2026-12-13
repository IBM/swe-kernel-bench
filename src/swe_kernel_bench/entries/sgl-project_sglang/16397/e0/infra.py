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

"""Workloads for the fused gated (RMS/Layer)Norm forward Triton kernel.

Shapes/dtypes/flags are taken from the PR's own benchmark
(benchmark/fla/benchmark_layernorm_gated.py: M in
{256, 512, 1024, 4096, 16384, 65536, 2**17, 2**18}, N=128, fp16, has_z=True,
has_bias=False, group_size=None, norm_before_gate=True, is_rms_norm=True) and
from its unit test (test/srt/test_fla_layernorm_guard.py: num_tokens=128,
hidden_size=256, bfloat16, the layernorm/rmsnorm/gate/group cases).
"""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class Workload:
    name: str
    M: int
    N: int
    dtype: torch.dtype = torch.float16
    has_z: bool = True
    has_bias: bool = False
    group_size: Optional[int] = None
    norm_before_gate: bool = True
    is_rms_norm: bool = True
    eps: float = 1e-6


# The benchmark's headline configuration and its M sweep (N=128, fp16, gated RMSNorm).
_BENCH_MS = [256, 512, 1024, 4096, 16384, 65536, 2**17, 2**18]

FULL_WORKLOADS = [
    Workload(f"rmsnorm_gate_pre_M{M}_N128_fp16", M=M, N=128) for M in _BENCH_MS
] + [
    # Unit-test cases: num_tokens=128, hidden_size=256, bfloat16.
    Workload(
        "layernorm_M128_N256_bf16",
        M=128,
        N=256,
        dtype=torch.bfloat16,
        has_z=False,
        has_bias=True,
        is_rms_norm=False,
    ),
    Workload(
        "rmsnorm_M128_N256_bf16",
        M=128,
        N=256,
        dtype=torch.bfloat16,
        has_z=False,
        is_rms_norm=True,
    ),
    Workload(
        "layernorm_gate_pre_M128_N256_bf16",
        M=128,
        N=256,
        dtype=torch.bfloat16,
        has_z=True,
        has_bias=True,
        norm_before_gate=True,
        is_rms_norm=False,
    ),
    Workload(
        "layernorm_gate_post_M128_N256_bf16",
        M=128,
        N=256,
        dtype=torch.bfloat16,
        has_z=True,
        has_bias=True,
        norm_before_gate=False,
        is_rms_norm=False,
    ),
    Workload(
        "rmsnorm_gate_pre_M128_N256_bf16",
        M=128,
        N=256,
        dtype=torch.bfloat16,
        has_z=True,
        norm_before_gate=True,
        is_rms_norm=True,
    ),
    Workload(
        "group_layernorm_M128_N256_g128_bf16",
        M=128,
        N=256,
        dtype=torch.bfloat16,
        has_z=False,
        has_bias=True,
        group_size=128,
        is_rms_norm=False,
    ),
    Workload(
        "group_rmsnorm_M128_N256_g128_bf16",
        M=128,
        N=256,
        dtype=torch.bfloat16,
        has_z=False,
        group_size=128,
        is_rms_norm=True,
    ),
]

QUICK_WORKLOADS = [
    Workload("rmsnorm_gate_pre_M16384_N128_fp16", M=16384, N=128),
    Workload(
        "layernorm_gate_pre_M128_N256_bf16",
        M=128,
        N=256,
        dtype=torch.bfloat16,
        has_z=True,
        has_bias=True,
        norm_before_gate=True,
        is_rms_norm=False,
    ),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Same construction as the PR's benchmark / test: plain standard-normal
    # tensors in the workload dtype, contiguous.
    M, N, dtype = workload.M, workload.N, workload.dtype
    x = torch.randn(M, N, dtype=dtype, device=device).contiguous()
    weight = torch.randn(N, dtype=dtype, device=device).contiguous()
    bias = (
        torch.randn(N, dtype=dtype, device=device).contiguous()
        if workload.has_bias
        else None
    )
    z = (
        torch.randn(M, N, dtype=dtype, device=device).contiguous()
        if workload.has_z
        else None
    )
    return {
        "x": x,
        "weight": weight,
        "bias": bias,
        "eps": workload.eps,
        "z": z,
        "group_size": workload.group_size,
        "norm_before_gate": workload.norm_before_gate,
        "is_rms_norm": workload.is_rms_norm,
    }
