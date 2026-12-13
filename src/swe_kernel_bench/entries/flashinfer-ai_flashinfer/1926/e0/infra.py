# Upstream legal notices.
# Copyright (c) 2024 by FlashInfer team.
#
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

"""Workloads for mixed-dtype layernorm (bf16 input/output, fp32 gamma/beta).

Shapes, dtypes, eps and the input construction all come from
tests/utils/test_norm.py::test_layernorm, which parametrizes
batch_size over [1, 2, 3, 128] and hidden_size over [128, 129, 1024, 16384]
with dtype bfloat16, eps = 1e-6, and draws x/gamma/beta from torch.randn.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    hidden_size: int
    dtype: torch.dtype = torch.bfloat16
    eps: float = 1e-6


_BATCH_SIZES = [1, 2, 3, 128]
_HIDDEN_SIZES = [128, 129, 1024, 16384]

FULL_WORKLOADS = [
    Workload(f"bs{b}_h{h}", batch_size=b, hidden_size=h)
    for b in _BATCH_SIZES
    for h in _HIDDEN_SIZES
]

QUICK_WORKLOADS = [
    Workload("bs2_h1024", batch_size=2, hidden_size=1024),
    Workload("bs3_h129", batch_size=3, hidden_size=129),
    Workload("bs128_h16384", batch_size=128, hidden_size=16384),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    x = torch.randn(
        workload.batch_size, workload.hidden_size, dtype=workload.dtype, device=device
    )
    gamma = torch.randn(workload.hidden_size, dtype=torch.float32, device=device)
    beta = torch.randn(workload.hidden_size, dtype=torch.float32, device=device)
    return {"input": x, "gemma": gamma, "beta": beta, "eps": workload.eps}
