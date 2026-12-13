# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the batched gather-matvec (BGMV) shrink kernel.

Shapes/dtypes follow the punica correctness test that ships with the kernel:
num_loras=4, num_layers=1, r=8, bs=32, dtype in {float16, bfloat16}, and h1 drawn
from the list of supported hidden sizes.

The scaling factor is 1.0 rather than the test's 0.123: this kernel is reached as
the first of the two `dispatch_bgmv` calls, which is issued with a hard-coded 1.0
(the 0.123 is applied by the second call, on the other kernel).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    bs: int
    h1: int
    r: int
    num_loras: int
    num_layers: int
    layer_idx: int
    scale: float
    dtype: str


def _wl(name, *, bs, h1, r, num_loras=4, num_layers=1, layer_idx=0,
        scale=1.0, dtype="float16"):
    return Workload(name=name, bs=bs, h1=h1, r=r, num_loras=num_loras,
                    num_layers=num_layers, layer_idx=layer_idx, scale=scale,
                    dtype=dtype)


FULL_WORKLOADS = [
    _wl("bs32_h1_4096_r8_fp16", bs=32, h1=4096, r=8),
    _wl("bs32_h1_4096_r8_bf16", bs=32, h1=4096, r=8, dtype="bfloat16"),
    _wl("bs32_h1_4096_r16_fp16", bs=32, h1=4096, r=16),
    _wl("bs32_h1_4096_r64_fp16", bs=32, h1=4096, r=64),
    _wl("bs32_h1_11008_r8_fp16", bs=32, h1=11008, r=8),
    _wl("bs32_h1_11008_r16_bf16", bs=32, h1=11008, r=16, dtype="bfloat16"),
    _wl("bs32_h1_13824_r8_fp16", bs=32, h1=13824, r=8),
    _wl("bs32_h1_32000_r8_fp16", bs=32, h1=32000, r=8),
    _wl("bs32_h1_1280_r8_fp16", bs=32, h1=1280, r=8),
    _wl("bs32_h1_2752_r8_fp16", bs=32, h1=2752, r=8),
]

QUICK_WORKLOADS = [
    _wl("bs32_h1_4096_r8_fp16", bs=32, h1=4096, r=8),
    _wl("bs32_h1_11008_r16_bf16", bs=32, h1=11008, r=16, dtype="bfloat16"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = getattr(torch, workload.dtype)
    dev = torch.device(device)

    # wa_T_all: [num_loras, num_layers, r, h1] transposed LoRA A matrices.
    wa_T_all = torch.randn(workload.num_loras,
                           workload.num_layers,
                           workload.r,
                           workload.h1,
                           dtype=dtype,
                           device=dev)
    x = torch.randn(workload.bs, workload.h1, dtype=dtype, device=dev)
    indices = torch.randint(workload.num_loras, (workload.bs, ),
                            dtype=torch.long,
                            device=dev)
    # `add_lora` allocates the rank-sized stage-1 intermediate as
    # `torch.zeros((x.size(0), r), dtype=torch.float32)`, so that is what the
    # kernel accumulates into here.
    y = torch.zeros((workload.bs, workload.r),
                    dtype=torch.float32,
                    device=dev)

    return {
        "y": y,
        "x": x,
        "w_t_all": wa_T_all,
        "indicies": indices,
        "layer_idx": workload.layer_idx,
        "scale": workload.scale,
    }
