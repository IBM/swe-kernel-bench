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

"""Workloads for per-token dynamic FP8 quantization."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_dim: int
    dtype: torch.dtype = torch.float16


# Shapes from sgl-kernel/tests/test_per_token_quant_fp8.py
#   itertools.product([128, 256, 512], [512, 2048, 4096])
# plus the benchmark shapes from sgl-kernel/benchmark/bench_per_token_quant_fp8.py
#   x = torch.randn(batch_size * seq_len, 4096)  with batch_size in [16, 32, 64, 128]
#   and seq_len in [64, ..., 4096]
FULL_WORKLOADS = [
    Workload("tokens128_hidden512", num_tokens=128, hidden_dim=512),
    Workload("tokens128_hidden2048", num_tokens=128, hidden_dim=2048),
    Workload("tokens128_hidden4096", num_tokens=128, hidden_dim=4096),
    Workload("tokens256_hidden512", num_tokens=256, hidden_dim=512),
    Workload("tokens256_hidden2048", num_tokens=256, hidden_dim=2048),
    Workload("tokens256_hidden4096", num_tokens=256, hidden_dim=4096),
    Workload("tokens512_hidden512", num_tokens=512, hidden_dim=512),
    Workload("tokens512_hidden2048", num_tokens=512, hidden_dim=2048),
    Workload("tokens512_hidden4096", num_tokens=512, hidden_dim=4096),
    # benchmark: batch_size=16, seq_len=64 -> 1024 rows of 4096
    Workload("bench_1024x4096", num_tokens=1024, hidden_dim=4096),
    # benchmark: batch_size=16, seq_len=512 -> 8192 rows of 4096
    Workload("bench_8192x4096", num_tokens=8192, hidden_dim=4096),
    # benchmark: batch_size=32, seq_len=2048 -> 65536 rows of 4096
    Workload("bench_65536x4096", num_tokens=65536, hidden_dim=4096),
]

QUICK_WORKLOADS = [
    Workload("tokens128_hidden512", num_tokens=128, hidden_dim=512),
    Workload("tokens256_hidden4096", num_tokens=256, hidden_dim=4096),
    Workload("bench_1024x4096", num_tokens=1024, hidden_dim=4096),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # test_per_token_quant_fp8.py:
    #   x = torch.rand((num_tokens, hidden_dim), dtype=torch.float16, device=device)
    x = torch.rand(
        (workload.num_tokens, workload.hidden_dim),
        dtype=workload.dtype,
        device=device,
    )
    return {"input": x}
