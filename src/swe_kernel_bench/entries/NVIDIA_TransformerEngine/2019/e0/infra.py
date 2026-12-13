# Upstream legal notices.
# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workloads for MXFP8 scaling-factor swizzling of many grouped-GEMM operands."""

from dataclasses import dataclass, field
from typing import List, Tuple

import torch

MXFP8_BLOCK_SIZE = 32
SF_TILE_DIM_M = 128
SF_TILE_DIM_K = 4


@dataclass
class Workload:
    name: str
    # (rows, cols) of each operand's *data* tensor, one entry per GEMM operand.
    data_shapes: List[Tuple[int, int]] = field(default_factory=list)
    # True: row-wise (K-major) scaling factors. False: column-wise (M-major).
    rowwise: bool = True


def _scale_inv_shape(rows: int, cols: int, rowwise: bool) -> Tuple[int, int]:
    """Padded MXFP8 scale_inv shape for one operand, as the swizzle kernels see it.

    m is the padded scaling-factor row count (multiple of 128), k the padded column
    count (multiple of 4). Row-wise scale_inv is [rows, cols/32]; column-wise
    scale_inv is stored transposed, [rows/32, cols], and the kernels are called with
    m = cols, k = rows/32.
    """
    if rowwise:
        m, k = rows, cols // MXFP8_BLOCK_SIZE
    else:
        m, k = cols, rows // MXFP8_BLOCK_SIZE
    m = ((m + SF_TILE_DIM_M - 1) // SF_TILE_DIM_M) * SF_TILE_DIM_M
    k = ((k + SF_TILE_DIM_K - 1) // SF_TILE_DIM_K) * SF_TILE_DIM_K
    return m, k


# The multi-tensor (8-operand) shapes come from the PR's grouped-linear benchmark
# (benchmarks/linear/benchmark_grouped_linear.py: num_gemms=8, mkn (4096*8, 4096, 4096) in
# profile mode and (8192, 4096, 8192) by default; m is split evenly across the experts).
def _experts(num_gemms: int, m_per_gemm: int, k: int) -> List[Tuple[int, int]]:
    return [(m_per_gemm, k)] * num_gemms


FULL_WORKLOADS = [
    # Profile config of the PR: 8 experts, each mnk = (4096, 4096, 4096).
    Workload("row_8gemm_m4096_k4096", data_shapes=_experts(8, 4096, 4096), rowwise=True),
    Workload("col_8gemm_m4096_k4096", data_shapes=_experts(8, 4096, 4096), rowwise=False),
    # Default benchmark config: m=8192 split over 8 experts, k=4096.
    Workload("row_8gemm_m1024_k4096", data_shapes=_experts(8, 1024, 4096), rowwise=True),
    Workload("col_8gemm_m1024_k4096", data_shapes=_experts(8, 1024, 4096), rowwise=False),
    # Weight operands of the same grouped GEMM: 8 x (n=8192, k=4096).
    Workload("row_8gemm_n8192_k4096", data_shapes=_experts(8, 8192, 4096), rowwise=True),
    # Weight operands, column-wise scaling: 8 x (n=8192, k=4096).
    Workload("col_8gemm_n8192_k4096", data_shapes=_experts(8, 8192, 4096), rowwise=False),
]

QUICK_WORKLOADS = [
    Workload("row_8gemm_m1024_k4096", data_shapes=_experts(8, 1024, 4096), rowwise=True),
    Workload("col_8gemm_m1024_k4096", data_shapes=_experts(8, 1024, 4096), rowwise=False),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Scaling factors are E8M0 bytes; the swizzle kernels move raw bytes, so the test
    # suite fills them uniformly at random (tests/cpp/operator/test_swizzle.cu:
    # fillUniform on an MXFP8 tensor).
    scale_inv_list = []
    m_list = []
    k_list = []
    for rows, cols in workload.data_shapes:
        m, k = _scale_inv_shape(rows, cols, workload.rowwise)
        scale_inv_list.append(
            torch.randint(0, 256, (m, k), dtype=torch.uint8, device=device))
        m_list.append(m)
        k_list.append(k)
    return {
        "scale_inv_list": scale_inv_list,
        "m_list": m_list,
        "k_list": k_list,
        "rowwise": workload.rowwise,
    }
