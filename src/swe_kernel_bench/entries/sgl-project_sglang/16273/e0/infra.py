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

"""Workloads for the KV-cache store (scatter) benchmark.

Shapes/dtypes follow the PR's own benchmark (bench_store_cache.py) and test
(tests/test_store_cache.py): bfloat16 rows of ITEM_SIZE = [64, 128, 256, 512, 1024]
elements, batch sizes drawn from powers of two, and `indices` a random permutation
of the cache rows (so every destination row is distinct, as in production where
`loc` addresses distinct KV-cache slots).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    item_size: int
    cache_size: int = 2 * 1024 * 1024 // 8  # CACHE_SIZE in bench_store_cache.py


# bench_store_cache.py: ITEM_SIZE = [64, 128, 256, 512, 1024],
# BS_RANGE = [2**n for n in range(0, 15)]
_BENCH_CONFIGS = [
    (64, 1),
    (64, 16),
    (64, 256),
    (64, 4096),
    (128, 16),
    (128, 512),
    (128, 8192),
    (256, 1),
    (256, 64),
    (256, 2048),
    (256, 16384),
    (512, 16),
    (512, 1024),
    (512, 8192),
    (1024, 1),
    (1024, 16),
    (1024, 256),
    (1024, 2048),
    (1024, 16384),
]

FULL_WORKLOADS = [
    Workload(f"item{item_size}_bs{batch_size}", batch_size=batch_size, item_size=item_size)
    for item_size, batch_size in _BENCH_CONFIGS
]

# test_store_cache.py also covers non-power-of-two hidden dims (96, 98, 100) that
# exercise the kernel's unaligned epilogue path, with CACHE_SIZE = 1024 * 1024.
FULL_WORKLOADS += [
    Workload("item96_bs17", batch_size=17, item_size=96, cache_size=1024 * 1024),
    Workload("item98_bs33", batch_size=33, item_size=98, cache_size=1024 * 1024),
    Workload("item100_bs1025", batch_size=1025, item_size=100, cache_size=1024 * 1024),
]

QUICK_WORKLOADS = [
    # bench_store_cache.py CI config: BS_RANGE = [16], ITEM_SIZE = [1024]
    Workload("item1024_bs16", batch_size=16, item_size=1024),
    Workload("item64_bs256", batch_size=256, item_size=64),
    Workload("item98_bs33", batch_size=33, item_size=98, cache_size=1024 * 1024),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = torch.bfloat16  # DTYPE in bench_store_cache.py / test_store_cache.py
    bs, item_size, cache_size = (
        workload.batch_size,
        workload.item_size,
        workload.cache_size,
    )

    k = torch.randn((bs, item_size), dtype=dtype, device=device)
    v = torch.randn((bs, item_size), dtype=dtype, device=device)
    k_cache = torch.randn((cache_size, item_size), dtype=dtype, device=device)
    v_cache = torch.randn((cache_size, item_size), dtype=dtype, device=device)
    # randperm => distinct destination rows, so the scatter is order-independent
    indices = torch.randperm(cache_size, device=device)[:bs]

    return {
        "k": k,
        "v": v,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "indices": indices,
    }
