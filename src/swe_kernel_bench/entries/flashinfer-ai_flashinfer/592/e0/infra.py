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

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    hidden_size: int
    dtype: str = "float16"
    eps: float = 1e-6


# batch sizes and hidden sizes swept by benchmarks/bench_fused_add_rmsnorm.py
# (--batch-sizes default [1, 19, 99, 989], --hidden-sizes default
# [111, 500, 1024, 3072, 4096, 8192], --dtypes default ["float16"], eps = 1e-6).
# The 111 and 500 hidden sizes are omitted: for float16 they give vec_size
# gcd(8, d) of 1 and 4 with 128 threads, so rounds * num_threads * VEC_SIZE
# overshoots d (128 > 111, 512 > 500) and the shared-memory region indexed by
# the inactive tail threads lies past the (num_warps + d)-float allocation.
_BATCH_SIZES = [1, 19, 99, 989]
_HIDDEN_SIZES = [1024, 3072, 4096, 8192]

FULL_WORKLOADS = [
    Workload(
        f"bs{bs}_hidden{hs}_float16",
        batch_size=bs,
        hidden_size=hs,
        dtype="float16",
        eps=1e-6,
    )
    for bs in _BATCH_SIZES
    for hs in _HIDDEN_SIZES
]

QUICK_WORKLOADS = [
    Workload("bs19_hidden1024_float16", batch_size=19, hidden_size=1024, eps=1e-6),
    Workload("bs989_hidden4096_float16", batch_size=989, hidden_size=4096, eps=1e-6),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = getattr(torch, workload.dtype)
    # mirrors the benchmark: x = randn((batch, hidden)), residual = randn_like(x),
    # weight = randn(hidden)
    x = torch.randn((workload.batch_size, workload.hidden_size), dtype=dtype, device=device)
    residual = torch.randn_like(x)
    weight = torch.randn(workload.hidden_size, dtype=dtype, device=device)
    return {"x": x, "residual": residual, "weight": weight, "eps": workload.eps}
