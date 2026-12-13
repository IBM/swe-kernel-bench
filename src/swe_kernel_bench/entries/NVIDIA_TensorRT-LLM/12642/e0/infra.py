# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

"""Workloads for two-stage FlashDecoding paged decode attention.

Shapes follow the PR's decode unit test parametrization
(tests/.../test_triton_paged_attention.py::TestTritonPagedDecodeKernel):
batch_size in {1, 4, 8}, (n_heads, n_kv_heads) in {(8, 8), (32, 8)},
head_dim in {64, 128}, seq_len in {64, 256, 512}, page_size = 16, float16.
"""

import math
from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    seq_len: int
    page_size: int = 16


FULL_WORKLOADS = [
    Workload("b1_h8_kv8_d64_s64", batch_size=1, n_heads=8, n_kv_heads=8, head_dim=64, seq_len=64),
    Workload("b4_h8_kv8_d64_s256", batch_size=4, n_heads=8, n_kv_heads=8, head_dim=64, seq_len=256),
    Workload(
        "b4_h32_kv8_d128_s256", batch_size=4, n_heads=32, n_kv_heads=8, head_dim=128, seq_len=256
    ),
    Workload("b8_h8_kv8_d128_s512", batch_size=8, n_heads=8, n_kv_heads=8, head_dim=128, seq_len=512),
    Workload(
        "b8_h32_kv8_d64_s512", batch_size=8, n_heads=32, n_kv_heads=8, head_dim=64, seq_len=512
    ),
    Workload(
        "b8_h32_kv8_d128_s512", batch_size=8, n_heads=32, n_kv_heads=8, head_dim=128, seq_len=512
    ),
]

QUICK_WORKLOADS = [
    Workload("b1_h8_kv8_d64_s64", batch_size=1, n_heads=8, n_kv_heads=8, head_dim=64, seq_len=64),
    Workload(
        "b4_h32_kv8_d128_s256", batch_size=4, n_heads=32, n_kv_heads=8, head_dim=128, seq_len=256
    ),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    batch_size = workload.batch_size
    n_heads = workload.n_heads
    n_kv_heads = workload.n_kv_heads
    head_dim = workload.head_dim
    seq_len = workload.seq_len
    page_size = workload.page_size
    dtype = torch.float16

    num_pages_per_seq = (seq_len + page_size - 1) // page_size
    num_blocks = batch_size * num_pages_per_seq + 5

    # Decode query: a single token per sequence.
    q = torch.randn(batch_size, n_heads, head_dim, dtype=dtype, device=device)

    # K, V for the full cached sequence.
    k = torch.randn(batch_size, seq_len, n_kv_heads, head_dim, dtype=dtype, device=device)
    v = torch.randn(batch_size, seq_len, n_kv_heads, head_dim, dtype=dtype, device=device)

    # Page table: sequential pages per sequence.
    kv_indptr = torch.arange(
        0,
        (batch_size + 1) * num_pages_per_seq,
        num_pages_per_seq,
        dtype=torch.int32,
        device=device,
    )[: batch_size + 1]
    kv_indices = torch.arange(
        0, batch_size * num_pages_per_seq, dtype=torch.int32, device=device
    )
    last_token_in_page = seq_len % page_size
    kv_last_page_len = torch.full(
        (batch_size,),
        last_token_in_page if last_token_in_page > 0 else page_size,
        dtype=torch.int32,
        device=device,
    )

    # Scatter K/V into the combined HND paged cache
    # [num_blocks, 2, n_kv_heads, page_size, head_dim].
    kv_cache = torch.zeros(
        num_blocks, 2, n_kv_heads, page_size, head_dim, dtype=dtype, device=device
    )
    positions = torch.arange(seq_len, device=device)
    page_idx_in_seq = positions // page_size  # [seq_len]
    offset_in_page = positions % page_size  # [seq_len]
    # Physical page holding token t of sequence b.
    physical_pages = kv_indices[
        (kv_indptr[:batch_size, None] + page_idx_in_seq[None, :]).long()
    ].long()  # [B, seq_len]

    # Flat (block, kv, head, token) row index into the cache viewed as [-1, head_dim].
    kv_stride_block = 2 * n_kv_heads * page_size
    kv_stride_kv = n_kv_heads * page_size
    head_ids = torch.arange(n_kv_heads, device=device)
    row_bt = physical_pages * kv_stride_block + offset_in_page[None, :]  # [B, seq_len]
    rows_k = (row_bt[:, :, None] + head_ids[None, None, :] * page_size).reshape(-1)
    rows_v = rows_k + kv_stride_kv

    cache_flat = kv_cache.view(-1, head_dim)
    cache_flat.index_copy_(0, rows_k, k.reshape(-1, head_dim))
    cache_flat.index_copy_(0, rows_v, v.reshape(-1, head_dim))

    return {
        "q": q,
        "kv_cache": kv_cache,
        "kv_indices": kv_indices,
        "kv_indptr": kv_indptr,
        "kv_last_page_len": kv_last_page_len,
        "sm_scale": 1.0 / math.sqrt(head_dim),
    }
