# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

from dataclasses import dataclass

import torch

BLOCK_SIZE = 16


@dataclass
class Workload:
    name: str
    m: int          # rows per batch (output rows for 2D)
    packed_k: int   # packed uint8 columns; k == 2 * packed_k
    experts: int = 0  # 0 => 2D input, >0 => 3D [experts, m, packed_k]


# Shapes from the PR's benchmark table (tensor_fp4 shapes, i.e. packed_k):
#   dequantize 2D base [512, 1024], 2D 2x rows [1024, 1024],
#   2D 4x rows [2048, 1024], 2D 2x cols [512, 2048],
#   3D base [128, 768, 1024], 3D 2x experts [256, 768, 1024],
#   3D 2x rows [128, 1536, 1024], 3D 2x cols [128, 768, 2048]
FULL_WORKLOADS = [
    Workload("2D_base_512x1024", m=512, packed_k=1024),
    Workload("2D_2x_rows_1024x1024", m=1024, packed_k=1024),
    Workload("2D_4x_rows_2048x1024", m=2048, packed_k=1024),
    Workload("2D_2x_cols_512x2048", m=512, packed_k=2048),
    Workload("3D_base_128x768x1024", m=768, packed_k=1024, experts=128),
    Workload("3D_2x_experts_256x768x1024", m=768, packed_k=1024, experts=256),
    Workload("3D_2x_rows_128x1536x1024", m=1536, packed_k=1024, experts=128),
    Workload("3D_2x_cols_128x768x2048", m=768, packed_k=2048, experts=128),
]

QUICK_WORKLOADS = [
    Workload("2D_base_512x1024", m=512, packed_k=1024),
    Workload("3D_base_128x768x1024", m=768, packed_k=1024, experts=128),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    m, packed_k, experts = workload.m, workload.packed_k, workload.experts
    k = packed_k * 2
    num_blocks = k // BLOCK_SIZE

    if experts > 0:
        fp4_shape = (experts, m, packed_k)
        sf_shape = (experts, m, num_blocks)
        # 3D: one global scale per expert, as stacked from the per-expert
        # ``weight_scale_2`` tensors of an NVFP4 checkpoint.
        global_scale = (
            torch.rand(experts, dtype=torch.float32, device=device) * 0.02 + 0.005
        )
    else:
        fp4_shape = (m, packed_k)
        sf_shape = (m, num_blocks)
        # 2D: a single ``weight_scale_2`` scalar.
        global_scale = torch.tensor(0.01, dtype=torch.float32, device=device)

    # Packed NVFP4 weights: every uint8 byte holds two E2M1 values and every
    # bit pattern is a legal pair, so raw random bytes are valid input.
    tensor_fp4 = torch.randint(0, 256, fp4_shape, dtype=torch.uint8, device=device)

    # Per-16-element block scales, stored as float8_e4m3fn (positive
    # magnitudes, as produced by NVFP4 quantization).
    tensor_sf = (torch.rand(sf_shape, dtype=torch.float32, device=device) * 6.0 + 0.5).to(
        torch.float8_e4m3fn
    )

    return {
        "tensor_fp4": tensor_fp4,
        "tensor_sf": tensor_sf,
        "global_scale": global_scale,
        "dtype": torch.bfloat16,
        "block_size": BLOCK_SIZE,
    }
