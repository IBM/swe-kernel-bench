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

"""Workloads for in-place future-token-ID resolution.

Sizes and tensor construction follow the PR's own benchmark
(``bench_resolve_future_token_ids.py``): ``size`` elements drawn from
``randint(-map_size + 1, 50000)`` with a ``map_size = 8192`` lookup table drawn
from ``randint(0, 50000)``, both int64. The ``all_negative`` /
``all_non_negative`` / ``zeros`` patterns and the int32 dtype and odd sizes
(127, 255, 4097) come from the PR's unit tests
(``test_resolve_future_token_ids.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    size: int
    map_size: int = 8192
    dtype: torch.dtype = torch.int64
    pattern: str = "mixed"


# Benchmark sweep: the PR's full range [2**n for n in range(4, 16)] — 16 … 32768
# elements, mixed sign, int64, map_size 8192.
FULL_WORKLOADS = [
    Workload("mixed_16", size=16),
    Workload("mixed_32", size=32),
    Workload("mixed_64", size=64),
    Workload("mixed_128", size=128),
    Workload("mixed_256", size=256),
    Workload("mixed_512", size=512),
    Workload("mixed_1024", size=1024),
    Workload("mixed_2048", size=2048),
    Workload("mixed_4096", size=4096),
    Workload("mixed_8192", size=8192),
    Workload("mixed_16384", size=16384),
    Workload("mixed_32768", size=32768),
    # Test-derived coverage: odd sizes, int32, and the input patterns.
    Workload("mixed_127", size=127),
    Workload("mixed_4097", size=4097),
    Workload("mixed_4096_int32", size=4096, dtype=torch.int32),
    Workload("mixed_32768_int32", size=32768, dtype=torch.int32),
    Workload("all_negative_4096", size=4096, pattern="all_negative"),
    Workload("all_non_negative_4096", size=4096, map_size=16,
             pattern="all_non_negative"),
    Workload("zeros_4096", size=4096, map_size=16, pattern="zeros"),
]

QUICK_WORKLOADS = [
    Workload("mixed_256", size=256),
    Workload("mixed_4096", size=4096),
    Workload("all_negative_4096", size=4096, pattern="all_negative"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    map_size = workload.map_size
    dtype = workload.dtype

    future_token_ids_map = torch.randint(
        0, 50000, (map_size,), dtype=dtype, device=device
    )

    if workload.pattern == "mixed":
        input_ids = torch.randint(
            -map_size + 1, 50000, (workload.size,), dtype=dtype, device=device
        )
    elif workload.pattern == "all_negative":
        input_ids = -torch.randint(
            1, map_size, (workload.size,), dtype=dtype, device=device
        )
    elif workload.pattern == "all_non_negative":
        input_ids = torch.randint(
            0, 50000, (workload.size,), dtype=dtype, device=device
        )
    elif workload.pattern == "zeros":
        input_ids = torch.zeros(workload.size, dtype=dtype, device=device)
    else:
        raise ValueError(f"unknown pattern {workload.pattern!r}")

    return {
        "input_ids": input_ids,
        "future_token_ids_map": future_token_ids_map,
    }
