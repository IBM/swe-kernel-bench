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

"""Workloads for the NSA indexer K-cache quantize-and-store benchmark.

Shapes/dtypes and the input construction follow the kernel's own test
(``test/registered/kernels/ops/attention/test_fused_store_index_cache.py``):
``key`` is ``randn(num_tokens, 128)`` in bfloat16 and ``out_cache_loc`` is
``base_index + randperm(num_tokens)`` in int64, with ``page_size = 64`` and a
paged uint8 buffer of ``page_size * (128 + 4)`` bytes per page.

The paged ``index_k_with_scale`` buffer is allocated here and passed in as an
input, mirroring production where the store writes into the KV pool's existing
buffer; both implementations mutate it in place and return views over it.
"""

from dataclasses import dataclass

import torch

PAGE_SIZE = 64
HEAD_DIM = 128
BYTES_PER_TOKEN = HEAD_DIM + 4  # 128 fp8 bytes + 4 scale bytes


@dataclass
class Workload:
    name: str
    num_tokens: int
    base_index: int
    page_size: int = PAGE_SIZE


FULL_WORKLOADS = [
    Workload("tokens1_base0", num_tokens=1, base_index=0),
    Workload("tokens32_base0", num_tokens=32, base_index=0),
    Workload("tokens64_base0", num_tokens=64, base_index=0),
    Workload("tokens128_base64", num_tokens=128, base_index=64),
    Workload("tokens257_base65", num_tokens=257, base_index=65),
    Workload("tokens512_base0", num_tokens=512, base_index=0),
]

QUICK_WORKLOADS = [
    Workload("tokens64_base0", num_tokens=64, base_index=0),
    Workload("tokens257_base65", num_tokens=257, base_index=65),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    num_tokens = workload.num_tokens
    page_size = workload.page_size

    key = torch.randn(
        (num_tokens, HEAD_DIM), device=device, dtype=torch.bfloat16
    )
    out_cache_loc = (
        workload.base_index
        + torch.randperm(num_tokens, device=device, dtype=torch.int64)
    ).contiguous()

    # number of pages the paged buffer needs to cover the largest location
    max_loc = workload.base_index + num_tokens - 1
    num_pages = max_loc // page_size + 2

    # the paged index_k_with_scale buffer the store writes into, as the pool
    # allocates it: (num_pages, page_size * (128 + 4)) uint8
    index_k_with_scale = torch.zeros(
        (num_pages, page_size * BYTES_PER_TOKEN), device=device, dtype=torch.uint8
    )

    return {
        "key": key,
        "index_k_with_scale": index_k_with_scale,
        "out_cache_loc": out_cache_loc,
        "page_size": page_size,
    }
