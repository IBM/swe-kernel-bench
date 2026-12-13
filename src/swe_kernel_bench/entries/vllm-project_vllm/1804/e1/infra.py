# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the batched gather-matvec expand (LoRA up-projection) stage."""

from dataclasses import dataclass

import torch

# Shapes follow tests/lora/test_punica.py: num_loras=4, num_layers=1, r=8,
# bs=32, scale=0.123, and h2 drawn from the model hidden sizes the kernel is
# instantiated for. The x operand is the float32 accumulation buffer that
# add_lora() allocates for the A-stage output, so feat_in == r.
_NUM_LORAS = 4
_NUM_LAYERS = 1
_BATCH_SIZE = 32
_SCALE = 0.123


@dataclass
class Workload:
    name: str
    bs: int
    r: int
    h2: int
    dtype: str
    num_loras: int = _NUM_LORAS
    num_layers: int = _NUM_LAYERS
    scale: float = _SCALE


def _wl(r: int, h2: int, dtype: str, bs: int = _BATCH_SIZE) -> Workload:
    return Workload(name=f"bs{bs}_r{r}_h{h2}_{dtype}",
                    bs=bs,
                    r=r,
                    h2=h2,
                    dtype=dtype)


FULL_WORKLOADS = [
    # Llama-family hidden sizes at the default rank of the tests.
    _wl(8, 1024, "float16"),
    _wl(8, 4096, "float16"),
    _wl(8, 5120, "float16"),
    _wl(8, 11008, "float16"),
    _wl(8, 32000, "float16"),
    _wl(8, 4096, "bfloat16"),
    _wl(8, 11008, "bfloat16"),
    _wl(8, 32000, "bfloat16"),
    # Higher LoRA ranks the dispatcher is instantiated for (max rank 64).
    _wl(16, 4096, "float16"),
    _wl(32, 4096, "float16"),
    _wl(64, 4096, "float16"),
    _wl(64, 11008, "bfloat16"),
]

QUICK_WORKLOADS = [
    _wl(8, 1024, "float16"),
    _wl(8, 4096, "bfloat16"),
    _wl(64, 4096, "float16"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = getattr(torch, workload.dtype)

    # wb_T_all: [num_loras, num_layers, h2, r]
    w_t_all = torch.randn(workload.num_loras,
                          workload.num_layers,
                          workload.h2,
                          workload.r,
                          dtype=dtype,
                          device=device)
    indicies = torch.randint(workload.num_loras, (workload.bs, ),
                             dtype=torch.long,
                             device=device)
    # x is the float32 buffer holding the A-stage output.
    x = torch.randn(workload.bs,
                    workload.r,
                    dtype=torch.float32,
                    device=device)
    y = torch.randn(workload.bs, workload.h2, dtype=dtype, device=device)

    return {
        "y": y,
        "x": x,
        "w_t_all": w_t_all,
        "indicies": indicies,
        "layer_idx": 0,
        "scale": workload.scale,
    }
