# Upstream legal notices.
# Copyright (c) 2022-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workloads for the fused FP8 transpose + dbias benchmark."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    N: int  # num_rows of the input  (first dim, reduced over for dbias)
    H: int  # row_length of the input (second dim, length of dbias)


# Shapes taken from tests/cpp/operator/test_cast_transpose_dbias.cu, the test
# case list for the sibling fused-dbias transpose operator.
FULL_WORKLOADS = [
    Workload("N64_H400", N=64, H=400),
    Workload("N256_H256", N=256, H=256),
    Workload("N768_H1024", N=768, H=1024),
    Workload("N65536_H128", N=65536, H=128),
    Workload("N256_H65536", N=256, H=65536),
    Workload("N2048_H12288", N=2048, H=12288),
]

QUICK_WORKLOADS = [
    Workload("N256_H256", N=256, H=256),
    Workload("N64_H400", N=64, H=400),
    Workload("N768_H1024", N=768, H=1024),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # The operator consumes an already-cast FP8 gradient tensor plus the
    # scale_inv of the FP8 tensor meta, mirroring how the backward pass feeds
    # it: a normally-distributed gradient is cast to FP8 under a scale derived
    # from its amax, and scale_inv is the reciprocal of that scale.
    ref = torch.randn(workload.N, workload.H, device=device, dtype=torch.float32)

    fp8_max = 448.0  # e4m3 max representable magnitude
    amax = ref.abs().max()
    scale = torch.where(amax > 0, fp8_max / amax, torch.ones_like(amax))
    scale_inv = (1.0 / scale).reshape(1).contiguous()

    inp = (ref * scale).to(torch.float8_e4m3fn)

    return {
        "inp": inp,
        "scale_inv": scale_inv,
        "grad_bias_dtype": torch.bfloat16,
    }
