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

"""Workloads for the MLA paged-KV decode benchmark.

Two configurations documented by the PR are covered:

* the repository test (tests/test_mla_decode_kernel.py, ``__main__``): the
  DeepSeek-V2 MLA decode shape with 128 query heads, kv_lora_rank
  (head_dim_ckv) = 512, qk_rope_head_dim (head_dim_kpe) = 64, bsz = 6,
  kv_len = 640, page_size = 16 and fp16 q / kv;
* the A100 benchmark the PR was measured with (bench_deepseek_mla_decode):
  batch_size = 768, seq_len = 1024 and 2048, num_heads = 64, page_size = 1,
  q_pe / kpe zero-filled.

The scheduler state (request_indices / kv_tile_indices / kv_chunk_size_ptr) is
built here rather than inside the timed call, mirroring the upstream API where
it is produced by ``plan()`` and only the decode launch happens in ``run()``.
Values correspond to the single-chunk (no split-KV) schedule.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    kv_len: int
    num_qo_heads: int
    page_size: int
    zero_pe: bool = False
    head_dim_ckv: int = 512
    head_dim_kpe: int = 64


FULL_WORKLOADS = [
    # tests/test_mla_decode_kernel.py __main__ configuration
    Workload("bsz6_kv640_h128_page16", batch_size=6, kv_len=640, num_qo_heads=128, page_size=16),
    # benchmark configurations reported for this PR on A100 SXM4 40GB
    Workload(
        "bsz768_kv1024_h64_page1",
        batch_size=768,
        kv_len=1024,
        num_qo_heads=64,
        page_size=1,
        zero_pe=True,
    ),
    Workload(
        "bsz768_kv2048_h64_page1",
        batch_size=768,
        kv_len=2048,
        num_qo_heads=64,
        page_size=1,
        zero_pe=True,
    ),
]

QUICK_WORKLOADS = [
    Workload("bsz6_kv640_h128_page16", batch_size=6, kv_len=640, num_qo_heads=128, page_size=16),
    Workload(
        "bsz768_kv1024_h64_page1",
        batch_size=768,
        kv_len=1024,
        num_qo_heads=64,
        page_size=1,
        zero_pe=True,
    ),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    bsz = workload.batch_size
    kv_len = workload.kv_len
    num_heads = workload.num_qo_heads
    ckv_dim = workload.head_dim_ckv
    kpe_dim = workload.head_dim_kpe
    page_size = workload.page_size

    assert kv_len % page_size == 0, "kv_len must be a multiple of page_size"
    num_pages_per_seq = kv_len // page_size
    total_num_pages = num_pages_per_seq * bsz

    # q_nope / q_pe come out of the projections of the mat-absorbed decode path
    # and are cast to fp16; the caches hold the RMS-normed compressed kv and k_pe.
    q_nope = torch.randn(bsz, num_heads, ckv_dim, device=device, dtype=torch.float16)
    paged_ckv_cache = torch.randn(
        total_num_pages, page_size, ckv_dim, device=device, dtype=torch.float16
    )
    if workload.zero_pe:
        # the PR's benchmark zero-fills the rope parts
        q_pe = torch.zeros(bsz, num_heads, kpe_dim, device=device, dtype=torch.float16)
        paged_kpe_cache = torch.zeros(
            total_num_pages, page_size, kpe_dim, device=device, dtype=torch.float16
        )
    else:
        q_pe = torch.randn(bsz, num_heads, kpe_dim, device=device, dtype=torch.float16)
        paged_kpe_cache = torch.randn(
            total_num_pages, page_size, kpe_dim, device=device, dtype=torch.float16
        )

    kv_indptr = torch.arange(0, bsz + 1, device=device, dtype=torch.int32) * num_pages_per_seq
    kv_indices = torch.arange(0, total_num_pages, device=device, dtype=torch.int32)
    kv_last_page_len = torch.full((bsz,), page_size, device=device, dtype=torch.int32)

    # scheduler state for the single-chunk (partition_kv == false) schedule,
    # produced by plan() upstream and therefore outside the timed decode call.
    request_indices = torch.arange(bsz, device=device, dtype=torch.int32)
    kv_tile_indices = torch.zeros(bsz, device=device, dtype=torch.int32)
    kv_chunk_size_ptr = torch.full((1,), 1 << 30, device=device, dtype=torch.int32)

    return {
        "q_nope": q_nope,
        "q_pe": q_pe,
        "paged_ckv_cache": paged_ckv_cache,
        "paged_kpe_cache": paged_kpe_cache,
        "kv_indptr": kv_indptr,
        "kv_indices": kv_indices,
        "kv_last_page_len": kv_last_page_len,
        "request_indices": request_indices,
        "kv_tile_indices": kv_tile_indices,
        "kv_chunk_size_ptr": kv_chunk_size_ptr,
        # softmax_scale = q_head_dim ** -0.5, q_head_dim = qk_nope_head_dim(128) +
        # qk_rope_head_dim(64) = 192
        "sm_scale": float(192 ** -0.5),
    }
