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

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_dim: int
    is_static: bool
    dtype: torch.dtype = torch.float16


# Shapes/dtypes come from the PR's own test and benchmark for this kernel:
#   sgl-kernel/tests/test_per_tensor_quant_fp8.py
#     itertools.product([128, 256, 512], [512, 2048, 4096]),
#     x = torch.rand((num_tokens, hidden_dim), dtype=torch.float16)
#     and both the dynamic-scale (scale=None -> is_static=False) and the
#     static-scale (scale=torch.rand(1)) call.
#   sgl-kernel/benchmark/bench_per_tensor_quant_fp8.py
#     x = torch.randn(batch_size * seq_len, 4096, dtype=torch.float16) with
#     batch_size in [16, 32, 64, 128], seq_len in [64, ..., 2048]; the smaller
#     configurations of that grid are used here (16*64=1024 and 16*256=4096
#     rows of 4096) so the reference fits alongside the target.
FULL_WORKLOADS = [
    Workload("t128_h512_static", num_tokens=128, hidden_dim=512, is_static=True),
    Workload("t128_h512_dynamic", num_tokens=128, hidden_dim=512, is_static=False),
    Workload("t256_h2048_static", num_tokens=256, hidden_dim=2048, is_static=True),
    Workload("t256_h2048_dynamic", num_tokens=256, hidden_dim=2048, is_static=False),
    Workload("t512_h4096_static", num_tokens=512, hidden_dim=4096, is_static=True),
    Workload("t512_h4096_dynamic", num_tokens=512, hidden_dim=4096, is_static=False),
    # bench_per_tensor_quant_fp8.py: batch_size * seq_len rows of 4096
    Workload("bench_bs16_sl64", num_tokens=16 * 64, hidden_dim=4096, is_static=True),
    Workload("bench_bs16_sl256", num_tokens=16 * 256, hidden_dim=4096, is_static=True),
    Workload(
        "bench_bs16_sl256_dynamic", num_tokens=16 * 256, hidden_dim=4096, is_static=False
    ),
    Workload("bench_bs16_sl1024", num_tokens=16 * 1024, hidden_dim=4096, is_static=True),
]

QUICK_WORKLOADS = [
    Workload("t128_h512_static", num_tokens=128, hidden_dim=512, is_static=True),
    Workload("t256_h2048_dynamic", num_tokens=256, hidden_dim=2048, is_static=False),
    Workload("bench_bs16_sl64", num_tokens=16 * 64, hidden_dim=4096, is_static=True),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # test_per_tensor_quant_fp8.py builds the input with torch.rand (uniform in
    # [0, 1)) and, for the static path, the scale with torch.rand(1, float32).
    x = torch.rand(
        (workload.num_tokens, workload.hidden_dim), dtype=workload.dtype, device=device
    )
    if workload.is_static:
        scale = torch.rand(1, dtype=torch.float32, device=device)
    else:
        scale = None
    return {"input": x, "scale": scale}
