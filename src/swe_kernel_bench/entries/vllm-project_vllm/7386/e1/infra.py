# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    qweight_rows: int
    qweight_cols: int
    group_size: int


# Shapes taken from the parametrization of tests/kernels/test_awq_triton.py
# (qweight_rows in [3584, 18944, 128, 256, 512, 1024],
#  qweight_cols in [448, 576, 4736, 16, 32, 64, 128],
#  group_size in AWQ_TRITON_SUPPORTED_GROUP_SIZES = [-1, 32, 64, 128]).
FULL_WORKLOADS = [
    Workload("rows128_cols16_g32", qweight_rows=128, qweight_cols=16, group_size=32),
    Workload("rows128_cols128_g128", qweight_rows=128, qweight_cols=128, group_size=128),
    Workload("rows256_cols64_g64", qweight_rows=256, qweight_cols=64, group_size=64),
    Workload("rows512_cols128_gneg1", qweight_rows=512, qweight_cols=128, group_size=-1),
    Workload("rows1024_cols448_g128", qweight_rows=1024, qweight_cols=448, group_size=128),
    Workload("rows3584_cols448_g128", qweight_rows=3584, qweight_cols=448, group_size=128),
    Workload("rows3584_cols576_g128", qweight_rows=3584, qweight_cols=576, group_size=128),
    Workload("rows18944_cols448_g128", qweight_rows=18944, qweight_cols=448, group_size=128),
    Workload("rows3584_cols4736_g128", qweight_rows=3584, qweight_cols=4736, group_size=128),
]

QUICK_WORKLOADS = [
    Workload("rows128_cols16_g32", qweight_rows=128, qweight_cols=16, group_size=32),
    Workload("rows3584_cols448_g128", qweight_rows=3584, qweight_cols=448, group_size=128),
]


# qweight - [R     , C // 8], int32
# scales  - [R // G, C     ], float16
# zeros   - [R // G, C // 8], int32
def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    qweight_rows = workload.qweight_rows
    qweight_cols = workload.qweight_cols
    group_size = workload.group_size
    if group_size == -1:
        group_size = qweight_rows

    scales_rows = qweight_rows // group_size
    scales_cols = qweight_cols * 8
    zeros_rows = scales_rows
    zeros_cols = qweight_cols

    qweight = torch.randint(0,
                            torch.iinfo(torch.int32).max,
                            (qweight_rows, qweight_cols),
                            dtype=torch.int32,
                            device=device)
    scales = torch.rand(scales_rows,
                        scales_cols,
                        dtype=torch.float16,
                        device=device)
    zeros = torch.randint(0,
                          torch.iinfo(torch.int32).max,
                          (zeros_rows, zeros_cols),
                          dtype=torch.int32,
                          device=device)

    return {
        "qweight": qweight,
        "scales": scales,
        "zeros": zeros,
        "group_size": group_size,
    }
