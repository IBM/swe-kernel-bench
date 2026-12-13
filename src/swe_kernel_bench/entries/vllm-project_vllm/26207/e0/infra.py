# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the gated RMSNorm / LayerNorm forward Triton kernel.

Shapes follow the benchmark script in the PR description (N=128 -- Qwen3-Next GDN head
dim with tp=4 -- fp16, gate tensor z present, is_rms_norm=True, norm_before_gate=True,
no bias, M swept over 256..2**18) plus a few shapes from the PR's unit tests
(tests/kernels/test_fla_layernorm_guard.py: hidden sizes 64/128/256/1024, bf16,
LayerNorm and group-norm variants).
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


# PR benchmark table: M in {256, 512, 1024, 4096, 16384, 65536, 2**17, 2**18}, N=128,
# fp16, gated RMSNorm.
FULL_WORKLOADS = [
    Workload("gated_rms_M256_N128_fp16", M=256, N=128),
    Workload("gated_rms_M512_N128_fp16", M=512, N=128),
    Workload("gated_rms_M1024_N128_fp16", M=1024, N=128),
    Workload("gated_rms_M4096_N128_fp16", M=4096, N=128),
    Workload("gated_rms_M16384_N128_fp16", M=16384, N=128),
    Workload("gated_rms_M65536_N128_fp16", M=65536, N=128),
    Workload("gated_rms_M131072_N128_fp16", M=131072, N=128),
    Workload("gated_rms_M262144_N128_fp16", M=262144, N=128),
    # Unit-test shapes: bf16, other hidden sizes, LayerNorm and group-norm paths.
    Workload("gated_rms_M8191_N256_bf16", M=8191, N=256, dtype=torch.bfloat16),
    Workload("gated_rms_M32767_N1024_bf16", M=32767, N=1024, dtype=torch.bfloat16),
    Workload(
        "gated_ln_M16384_N128_bf16",
        M=16384,
        N=128,
        dtype=torch.bfloat16,
        has_bias=True,
        is_rms_norm=False,
    ),
    Workload(
        "gated_rms_group64_M16384_N128_fp16",
        M=16384,
        N=128,
        group_size=64,
    ),
    Workload(
        "gated_rms_normafter_M16384_N128_fp16",
        M=16384,
        N=128,
        norm_before_gate=False,
    ),
    Workload("rms_noz_M5789_N64_fp32", M=5789, N=64, dtype=torch.float32, has_z=False),
]

QUICK_WORKLOADS = [
    Workload("gated_rms_M4096_N128_fp16", M=4096, N=128),
    Workload("gated_rms_M65536_N128_fp16", M=65536, N=128),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Same construction as the PR benchmark script / unit tests: plain randn tensors,
    # contiguous, eps=1e-6.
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
        "eps": 1e-6,
        "z": z,
        "group_size": workload.group_size,
        "norm_before_gate": workload.norm_before_gate,
        "is_rms_norm": workload.is_rms_norm,
    }
