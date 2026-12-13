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

import math
from dataclasses import dataclass, field
from typing import List

import torch

CKV_DIM = 512
KPE_DIM = 64


@dataclass
class Workload:
    name: str
    kv_len: List[int] = field(default_factory=list)
    page_size: int = 16
    dtype: str = "float16"


def _seqlens(batch_size: int, seqlen: int) -> List[int]:
    return [seqlen // batch_size] * batch_size


# Shapes from tests/test_mla_page.py (kv_len_configs x page_size in {1, 16, 64})
# and benchmarks/bench_append_paged_mla_kv_cache.py (seqlen=5000, batch_size=8,
# page_len=16, dtype=float16; seqlen distributions: all-ones, one-long-rest-ones,
# single request, uniform split).
FULL_WORKLOADS = [
    Workload("kv45_page64", kv_len=[45], page_size=64),
    Workload("kv4096_page64", kv_len=[4096], page_size=64),
    Workload("kv45_8_25_page1", kv_len=[45, 8, 25], page_size=1),
    Workload("kv45_8_25_22_page16", kv_len=[45, 8, 25, 22], page_size=16),
    Workload("kv45_8_25_22_400_page64", kv_len=[45, 8, 25, 22, 400], page_size=64),
    Workload("kv45_8_25_22_100_page16", kv_len=[45, 8, 25, 22, 100], page_size=16),
    # benchmark configurations: batch_size=8, seqlen=5000, page_len=16
    Workload("bench_decode_bs8_page16", kv_len=[1] * 8, page_size=16),
    Workload("bench_prefill_one_long_bs8_page16", kv_len=[4993] + [1] * 7, page_size=16),
    Workload("bench_single_5000_page16", kv_len=[5000], page_size=16),
    Workload("bench_uniform_bs8_page16", kv_len=_seqlens(8, 5000), page_size=16),
]

QUICK_WORKLOADS = [
    Workload("kv45_8_25_22_100_page16", kv_len=[45, 8, 25, 22, 100], page_size=16),
    Workload("bench_uniform_bs8_page16", kv_len=_seqlens(8, 5000), page_size=16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    kv_len = list(workload.kv_len)
    page_size = workload.page_size
    dtype = getattr(torch, workload.dtype)

    nnz_kv = sum(kv_len)
    # tests/test_mla_page.py uses randn for the appended rows
    ckv_append = torch.randn(nnz_kv, CKV_DIM, dtype=dtype, device=device)
    kpe_append = torch.randn(nnz_kv, KPE_DIM, dtype=dtype, device=device)

    num_pages_per_req = torch.tensor(
        [math.ceil(l / page_size) for l in kv_len], dtype=torch.int32, device=device
    )
    kv_append_length = torch.tensor(kv_len, dtype=torch.int32, device=device)
    kv_append_indptr = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.cumsum(kv_append_length, dim=0, dtype=torch.int32),
        ]
    ).int()

    max_num_pages = int(num_pages_per_req.sum().item())
    ckv_cache = torch.zeros(
        max_num_pages, page_size, CKV_DIM, dtype=dtype, device=device
    )
    kpe_cache = torch.zeros(
        max_num_pages, page_size, KPE_DIM, dtype=dtype, device=device
    )
    kv_indptr = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.cumsum(num_pages_per_req, dim=0, dtype=torch.int32),
        ]
    ).int()
    kv_indices = torch.arange(max_num_pages, dtype=torch.int32, device=device)
    kv_last_page_len = torch.tensor(
        [l % page_size if l % page_size != 0 else page_size for l in kv_len],
        dtype=torch.int32,
        device=device,
    )

    # get_seq_lens(kv_indptr, kv_last_page_len, page_size)
    seq_lens = (
        torch.clamp(kv_indptr[1:] - kv_indptr[:-1] - 1, min=0) * page_size
        + kv_last_page_len
    ).int()

    # get_batch_indices_positions(kv_append_indptr, seq_lens, nnz_kv)
    batch_indices = torch.repeat_interleave(
        torch.arange(len(kv_len), dtype=torch.int32, device=device), kv_append_length
    ).int()
    offsets = torch.arange(nnz_kv, dtype=torch.int32, device=device)
    positions = (
        offsets + seq_lens[batch_indices.long()] - kv_append_indptr[1:][batch_indices.long()]
    ).int()

    return {
        "append_ckv": ckv_append,
        "append_kpe": kpe_append,
        "batch_indices": batch_indices,
        "positions": positions,
        "ckv_cache": ckv_cache,
        "kpe_cache": kpe_cache,
        "kv_indices": kv_indices,
        "kv_indptr": kv_indptr,
        "kv_last_page_len": kv_last_page_len,
    }
