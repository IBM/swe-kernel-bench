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

"""Workloads for the AWQ INT4 dequantization kernel.

Shapes and input construction follow sgl-kernel/benchmark/bench_awq_dequant.py
and sgl-kernel/tests/test_awq_dequant.py from the PR: the cartesian product of
qweight_row in {3584, 18944, 128, 256, 512, 1024} and qweight_col in
{448, 576, 4736, 16, 32, 64, 128}, with group_size == qweight_row (so scales /
qzeros have a single row).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    qweight_row: int
    qweight_col: int


# bench_awq_dequant.py / test_awq_dequant.py:
#   qweight_row_range  = [3584, 18944, 128, 256, 512, 1024]
#   qweight_cols_range = [448, 576, 4736, 16, 32, 64, 128]
_QWEIGHT_ROWS = [3584, 18944, 128, 256, 512, 1024]
_QWEIGHT_COLS = [448, 576, 4736, 16, 32, 64, 128]

FULL_WORKLOADS = [
    Workload(f"row{row}_col{col}", qweight_row=row, qweight_col=col)
    for row in _QWEIGHT_ROWS
    for col in _QWEIGHT_COLS
]

# Small subset spanning the extremes of the PR's sweep, plus the shape its
# calculate_diff() uses for the correctness check (3584 x 448).
QUICK_WORKLOADS = [
    Workload("row128_col16", qweight_row=128, qweight_col=16),
    Workload("row3584_col448", qweight_row=3584, qweight_col=448),
    Workload("row18944_col4736", qweight_row=18944, qweight_col=4736),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    qweight_row = workload.qweight_row
    qweight_col = workload.qweight_col

    qweight = torch.randint(
        0,
        torch.iinfo(torch.int32).max,
        (qweight_row, qweight_col),
        dtype=torch.int32,
        device=device,
    )
    group_size = qweight_row
    scales_row = qweight_row // group_size
    scales_col = qweight_col * 8
    scales = torch.rand(scales_row, scales_col, dtype=torch.float16, device=device)
    qzeros = torch.randint(
        0,
        torch.iinfo(torch.int32).max,
        (scales_row, qweight_col),
        dtype=torch.int32,
        device=device,
    )

    return {"qweight": qweight, "scales": scales, "qzeros": qzeros}
