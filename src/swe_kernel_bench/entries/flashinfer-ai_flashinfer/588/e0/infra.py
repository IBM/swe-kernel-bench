# Upstream legal notices.
# Copyright (c) 2023 by FlashInfer team.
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

"""Workloads for the paged-KV-cache append kernel.

Shapes/dtypes follow benchmarks/bench_append_paged_kv_cache.py (model configs
l1b/l3b/l8b/l70b-tp8, page_len=16, seqlen=5000, batch_size=8, float16) and
tests/test_page.py (nnz_kv=100, num_kv_heads=32, head_dim=128, page_size=16)
from flashinfer PR #588.

The appended key/value are always separately allocated contiguous
[nnz, num_heads, head_dim] tensors, matching the benchmark.
"""

from dataclasses import dataclass, field
from typing import List

import torch


@dataclass
class Workload:
    name: str
    # ragged append lengths, one per request in the batch
    seqlens: List[int] = field(default_factory=list)
    num_kv_heads: int = 8
    head_dim: int = 128
    page_size: int = 16
    dtype: str = "float16"


def _bench_workloads() -> List[Workload]:
    """The benchmark's four seqlen patterns x its four model configs."""
    seqlen, batch_size = 5000, 8
    patterns = {
        "decode": [1] * batch_size,
        "skew": [seqlen - batch_size + 1] + [1] * (batch_size - 1),
        "single": [seqlen],
        "uniform": [seqlen // batch_size] * batch_size,
    }
    models = {
        "l1b": (8, 64),
        "l3b": (8, 128),
        "l8b": (8, 128),
        "l70b-tp8": (1, 128),
    }
    out = []
    for model_name, (num_kv_heads, head_dim) in models.items():
        for pat_name, seqlens in patterns.items():
            out.append(
                Workload(
                    name=f"{model_name}_{pat_name}",
                    seqlens=list(seqlens),
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    page_size=16,
                )
            )
    return out


# tests/test_page.py: 45 + 8 + 25 + 22 = 100 = nnz_kv, 32 heads, head_dim 128.
# Only the contiguous case is benchmarked: the pre-PR binding required fully
# contiguous append_key/append_value (CHECK_INPUT), so a sliced-from-fused
# input has no pre-PR path to compare against.
_TEST_WORKLOADS = [
    Workload(
        name="test_page_contiguous",
        seqlens=[45, 8, 25, 22],
        num_kv_heads=32,
        head_dim=128,
        page_size=16,
    ),
]

FULL_WORKLOADS = _bench_workloads() + _TEST_WORKLOADS

QUICK_WORKLOADS = [
    # small batch size is the case the PR fixes
    Workload(name="l8b_decode", seqlens=[1] * 8, num_kv_heads=8, head_dim=128, page_size=16),
    Workload(name="l8b_single", seqlens=[5000], num_kv_heads=8, head_dim=128, page_size=16),
    _TEST_WORKLOADS[0],
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = getattr(torch, workload.dtype)
    seqlens = workload.seqlens
    page_size = workload.page_size
    num_kv_heads = workload.num_kv_heads
    head_dim = workload.head_dim
    nnz = sum(seqlens)
    batch_size = len(seqlens)

    # append keys/values: separately allocated contiguous [nnz, H, D] tensors,
    # exactly as benchmarks/bench_append_paged_kv_cache.py builds them.
    append_key = torch.rand(nnz, num_kv_heads, head_dim, dtype=dtype, device=device)
    append_value = torch.rand(nnz, num_kv_heads, head_dim, dtype=dtype, device=device)

    append_indptr = torch.tensor([0] + seqlens, device=device, dtype=torch.int32)
    append_indptr = torch.cumsum(append_indptr, 0, dtype=torch.int32)

    # page table: consecutive pages per request, as in the benchmark
    kv_indices_host: List[int] = []
    kv_indptr_host = [0]
    next_page_id = 0
    for seqlen in seqlens:
        npages = (seqlen + page_size - 1) // page_size
        kv_indices_host.extend(range(next_page_id, next_page_id + npages))
        next_page_id += npages
        kv_indptr_host.append(len(kv_indices_host))
    total_pages = next_page_id

    kv_indices = torch.tensor(kv_indices_host, device=device, dtype=torch.int32)
    kv_indptr = torch.tensor(kv_indptr_host, device=device, dtype=torch.int32)
    kv_last_page_len = torch.tensor(
        [(seqlen - 1) % page_size + 1 for seqlen in seqlens],
        device=device,
        dtype=torch.int32,
    )

    # NHD paged cache, one buffer for k and one for v
    paged_k_cache = torch.zeros(
        total_pages, page_size, num_kv_heads, head_dim, dtype=dtype, device=device
    )
    paged_v_cache = torch.zeros(
        total_pages, page_size, num_kv_heads, head_dim, dtype=dtype, device=device
    )

    # Ragged -> COO index conversion (the triton helper is a separate concern and
    # is not part of the timed region on either side): the appended tokens of
    # request b land at cache positions seq_len[b] - append_len[b] + j.
    seq_lens = (kv_indptr[1:] - kv_indptr[:-1] - 1) * page_size + kv_last_page_len
    batch_indices_host: List[int] = []
    positions_host: List[int] = []
    seq_lens_host = seq_lens.tolist()
    for b, append_len in enumerate(seqlens):
        start = seq_lens_host[b] - append_len
        batch_indices_host.extend([b] * append_len)
        positions_host.extend(range(start, start + append_len))
    batch_indices = torch.tensor(batch_indices_host, device=device, dtype=torch.int32)
    positions = torch.tensor(positions_host, device=device, dtype=torch.int32)

    return {
        "append_key": append_key,
        "append_value": append_value,
        "append_indptr": append_indptr,
        "batch_indices": batch_indices,
        "positions": positions,
        "paged_k_cache": paged_k_cache,
        "paged_v_cache": paged_v_cache,
        "kv_indices": kv_indices,
        "kv_indptr": kv_indptr,
        "kv_last_page_len": kv_last_page_len,
    }
