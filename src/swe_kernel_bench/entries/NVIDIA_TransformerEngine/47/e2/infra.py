# Upstream legal notices.
# Copyright (c) 2022-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workload definitions for the FP8 GeGLU-backward cast+transpose benchmark."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    N: int              # number of rows
    H: int              # half of the row length of the pre-activation input
    in_dtype: torch.dtype
    out_dtype: torch.dtype


# (N, H) pairs and the input/output dtype combinations exercised by the
# operator test for this kernel.
_SHAPES = [
    (64, 400),
    (4096, 2048),
    (768, 2816),
    (256, 5120),
    (128, 10240),
    (256, 256),
]

_IN_DTYPES = [torch.float32, torch.bfloat16, torch.float16]
_OUT_DTYPES = [torch.float8_e5m2, torch.float8_e4m3fn]

_DTYPES = [(idt, odt) for idt in _IN_DTYPES for odt in _OUT_DTYPES]


def _dtype_tag(dtype: torch.dtype) -> str:
    return {
        torch.float32: "fp32",
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
        torch.float8_e4m3fn: "e4m3",
        torch.float8_e5m2: "e5m2",
    }[dtype]


FULL_WORKLOADS = [
    Workload(
        name=f"N{N}_H{H}_{_dtype_tag(idt)}_{_dtype_tag(odt)}",
        N=N,
        H=H,
        in_dtype=idt,
        out_dtype=odt,
    )
    for (idt, odt) in _DTYPES
    for (N, H) in _SHAPES
]

QUICK_WORKLOADS = [
    Workload("N256_H256_bf16_e4m3", N=256, H=256,
             in_dtype=torch.bfloat16, out_dtype=torch.float8_e4m3fn),
    Workload("N64_H400_fp16_e5m2", N=64, H=400,
             in_dtype=torch.float16, out_dtype=torch.float8_e5m2),
    Workload("N4096_H2048_bf16_e4m3", N=4096, H=2048,
             in_dtype=torch.bfloat16, out_dtype=torch.float8_e4m3fn),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    N, H = workload.N, workload.H
    # Inputs and the FP8 scale are drawn uniformly from [-2, 1), matching the
    # tensor fill used by the operator test.
    grad = (torch.rand(N, H, device=device, dtype=torch.float32) * 3.0 - 2.0).to(
        workload.in_dtype
    )
    geglu_input = (
        torch.rand(N, 2 * H, device=device, dtype=torch.float32) * 3.0 - 2.0
    ).to(workload.in_dtype)
    scale = torch.rand(1, device=device, dtype=torch.float32) * 3.0 - 2.0
    return {
        "grad": grad,
        "geglu_input": geglu_input,
        "scale": scale,
        "out_dtype": workload.out_dtype,
    }
