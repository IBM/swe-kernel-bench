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

"""Workloads for the fused gated-activation (act_and_mul) kernel.

Shapes and dtype follow python/sglang/jit_kernel/benchmark/bench_activation.py from
sglang PR #21766: ``x = torch.randn(NUM_LAYERS, batch_size, 2 * dim, dtype=torch.bfloat16)``
with ``batch_size in [2**0 .. 2**14]``, ``dim in [1024, 4096, 6144, 8192]`` and the three
activation kinds ``silu`` / ``gelu`` / ``gelu_tanh``.  Each timed call operates on a single
``[batch_size, 2 * dim]`` slice (the benchmark loops over the NUM_LAYERS slices).
Additional small shapes come from python/sglang/jit_kernel/tests/test_activation.py
(e.g. ``(83, 1024)``, ``(2, 3, 512)`` flattened to 2-D), which also uses fp16 and fp32.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    dim: int  # hidden size of the output; input width is 2 * dim
    op_name: str  # "silu" | "gelu" | "gelu_tanh"
    dtype: torch.dtype = torch.bfloat16


_BENCH_DTYPE = torch.bfloat16

FULL_WORKLOADS = [
    # bench_activation.py grid (subset of batch sizes spanning 2**0 .. 2**14)
    Workload("silu_bs1_dim4096", num_tokens=1, dim=4096, op_name="silu", dtype=_BENCH_DTYPE),
    Workload("silu_bs8_dim4096", num_tokens=8, dim=4096, op_name="silu", dtype=_BENCH_DTYPE),
    Workload("silu_bs128_dim1024", num_tokens=128, dim=1024, op_name="silu", dtype=_BENCH_DTYPE),
    Workload("silu_bs1024_dim4096", num_tokens=1024, dim=4096, op_name="silu", dtype=_BENCH_DTYPE),
    Workload("silu_bs4096_dim6144", num_tokens=4096, dim=6144, op_name="silu", dtype=_BENCH_DTYPE),
    Workload("silu_bs16384_dim8192", num_tokens=16384, dim=8192, op_name="silu", dtype=_BENCH_DTYPE),
    Workload("gelu_bs1024_dim4096", num_tokens=1024, dim=4096, op_name="gelu", dtype=_BENCH_DTYPE),
    Workload("gelu_bs16384_dim1024", num_tokens=16384, dim=1024, op_name="gelu", dtype=_BENCH_DTYPE),
    Workload("gelu_tanh_bs1024_dim4096", num_tokens=1024, dim=4096, op_name="gelu_tanh", dtype=_BENCH_DTYPE),
    Workload("gelu_tanh_bs4096_dim8192", num_tokens=4096, dim=8192, op_name="gelu_tanh", dtype=_BENCH_DTYPE),
    # test_activation.py shapes / dtypes
    Workload("silu_t83_dim512_fp16", num_tokens=83, dim=512, op_name="silu", dtype=torch.float16),
    Workload("silu_t17_dim2048_fp32", num_tokens=17, dim=2048, op_name="silu", dtype=torch.float32),
    Workload("gelu_t6_dim256_fp16", num_tokens=6, dim=256, op_name="gelu", dtype=torch.float16),
]

QUICK_WORKLOADS = [
    Workload("silu_bs8_dim4096", num_tokens=8, dim=4096, op_name="silu", dtype=_BENCH_DTYPE),
    Workload("gelu_tanh_bs1024_dim4096", num_tokens=1024, dim=4096, op_name="gelu_tanh", dtype=_BENCH_DTYPE),
    Workload("silu_t17_dim2048_fp32", num_tokens=17, dim=2048, op_name="silu", dtype=torch.float32),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    x = torch.randn(
        workload.num_tokens,
        2 * workload.dim,
        dtype=workload.dtype,
        device=device,
    )
    return {"input": x, "op_name": workload.op_name}
