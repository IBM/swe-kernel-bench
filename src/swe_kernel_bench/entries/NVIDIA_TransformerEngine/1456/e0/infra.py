# Upstream legal notices.
# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workloads for the cross-entropy loss + input-gradient computation."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    B: int
    SQ: int
    V: int
    dtype: torch.dtype = torch.float32
    label_smoothing: float = 0.0


FULL_WORKLOADS = [
    Workload("B1_SQ64_V64000_fp32", B=1, SQ=64, V=64000),
    Workload("B2_SQ128_V64000_fp32", B=2, SQ=128, V=64000),
    Workload("B1_SQ128_V128000_fp32", B=1, SQ=128, V=128000),
    Workload("B2_SQ128_V128000_fp32", B=2, SQ=128, V=128000),
    Workload("B2_SQ128_V128000_bf16", B=2, SQ=128, V=128000, dtype=torch.bfloat16),
    Workload(
        "B2_SQ128_V64000_fp32_ls0.1",
        B=2,
        SQ=128,
        V=64000,
        label_smoothing=0.1,
    ),
]

QUICK_WORKLOADS = [
    Workload("B1_SQ64_V64000_fp32", B=1, SQ=64, V=64000),
    Workload("B2_SQ128_V128000_bf16", B=2, SQ=128, V=128000, dtype=torch.bfloat16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    _input = torch.rand((workload.B, workload.SQ, workload.V), dtype=workload.dtype, device=device)
    target = torch.randint(0, workload.V, (workload.B, workload.SQ), device=device)
    return {
        "_input": _input,
        "target": target,
        "label_smoothing": workload.label_smoothing,
    }
