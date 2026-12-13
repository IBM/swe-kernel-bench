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

"""Workloads for the per-token FP8 quantization warp kernel.

Shapes and dtype come from the PR's own benchmark
(sgl-kernel/benchmark/bench_per_token_quant_fp8.py): the input is a
`(batch_size * seq_len, hidden_dim)` float16 matrix with
`batch_size_range = [16, 32, 64, 128]`, `seq_len_range = [64 ... 4096]` and
`hidden_dim_range = [1368, 2048, 4096]`.

Only hidden_dim < 2048 is kept: that is the region the shared-memory staging
path applies to (`use_smem = (hidden_dim < 2048)`), so the 2048 and 4096 dims
of the benchmark grid are outside this entry's scope.  Of the benchmark's three
hidden dims that leaves 1368, which is also the dim the PR description's own
table reports the 14-17% speedup on.  hidden_dim 1368 is divisible by 8 but not
16, so it exercises the kVecSize = 8 instantiation.

The kernel under test is the warp-local one, which the library dispatches only
when `num_tokens >= sm_count * 2 * 8`, so every workload below uses
`num_tokens = batch_size * seq_len >= 4096` (>= 2 * 8 * 132 SMs on H100/H200),
taken from the benchmark's batch_size x seq_len grid.

Values are drawn the way the benchmark draws them (`torch.randn`).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_dim: int


# (batch_size, seq_len, hidden_dim) rows of bench_per_token_quant_fp8.py's
# `configs` grid, restricted to hidden_dim < 2048 (the region the PR's
# shared-memory path targets) and to num_tokens >= 4096 (so the warp kernel is
# the dispatched path).
_CONFIGS = [
    (16, 256, 1368),
    (16, 512, 1368),
    (16, 1024, 1368),
    (16, 2048, 1368),
    (16, 4096, 1368),
    (32, 4096, 1368),
    (64, 4096, 1368),
    (128, 4096, 1368),
]

FULL_WORKLOADS = [
    Workload(f"t{bs * sl}_h{hidden_dim}", num_tokens=bs * sl, hidden_dim=hidden_dim)
    for bs, sl, hidden_dim in _CONFIGS
]

QUICK_WORKLOADS = [
    Workload("t4096_h1368", num_tokens=4096, hidden_dim=1368),
    Workload("t32768_h1368", num_tokens=32768, hidden_dim=1368),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # bench_per_token_quant_fp8.py: torch.randn(batch_size * seq_len, hidden_dim,
    # device="cuda", dtype=torch.float16)
    x = torch.randn(
        workload.num_tokens,
        workload.hidden_dim,
        device=device,
        dtype=torch.float16,
    )
    return {"input": x}
