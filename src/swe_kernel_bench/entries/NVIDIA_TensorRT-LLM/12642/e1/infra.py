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

"""Workloads for Triton paged context/prefill attention.

Shapes, dtypes and the tensor/metadata construction all follow
tests/unittest/auto_deploy/singlegpu/custom_ops/attention/test_triton_paged_attention.py
::TestTritonPagedContextKernel::test_context_kernel_vs_pytorch_reference from
NVIDIA/TensorRT-LLM PR #12642: page_size=16, fp16 tensors drawn from torch.randn,
sequential page assignment, and pure prefill metadata (q_len == kv_len per sequence).
"""

import math
from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    seq_len: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    page_size: int = 16


# A subset of the PR test's parametrization
# (test_context_kernel_vs_pytorch_reference): batch_size in {1, 2},
# (n_heads, n_kv_heads) in {(8, 8), (32, 8)}, head_dim in {64, 128},
# seq_len in {32, 64, 128, 512}.
# Only the seq_len values below 512 are used: the launcher dispatches max_q_len >= 512
# to a gather + cuDNN SDPA path, so a 512 workload would never reach the
# _paged_context_kernel this entry extracts. Every case below is one of the test's own
# parameter combinations; no shape is interpolated or invented.
FULL_WORKLOADS = [
    Workload("b1_s32_h8_kv8_d64", batch_size=1, seq_len=32, n_heads=8, n_kv_heads=8, head_dim=64),
    Workload("b1_s64_h8_kv8_d64", batch_size=1, seq_len=64, n_heads=8, n_kv_heads=8, head_dim=64),
    Workload(
        "b1_s128_h8_kv8_d64", batch_size=1, seq_len=128, n_heads=8, n_kv_heads=8, head_dim=64
    ),
    Workload(
        "b1_s128_h8_kv8_d128", batch_size=1, seq_len=128, n_heads=8, n_kv_heads=8, head_dim=128
    ),
    Workload(
        "b1_s128_h32_kv8_d128", batch_size=1, seq_len=128, n_heads=32, n_kv_heads=8, head_dim=128
    ),
    Workload(
        "b2_s128_h32_kv8_d128", batch_size=2, seq_len=128, n_heads=32, n_kv_heads=8, head_dim=128
    ),
    Workload(
        "b2_s128_h8_kv8_d64", batch_size=2, seq_len=128, n_heads=8, n_kv_heads=8, head_dim=64
    ),
    Workload("b2_s64_h32_kv8_d128", batch_size=2, seq_len=64, n_heads=32, n_kv_heads=8, head_dim=128),
    Workload("b2_s32_h32_kv8_d128", batch_size=2, seq_len=32, n_heads=32, n_kv_heads=8, head_dim=128),
]

QUICK_WORKLOADS = [
    Workload("b1_s128_h8_kv8_d64", batch_size=1, seq_len=128, n_heads=8, n_kv_heads=8, head_dim=64),
    Workload(
        "b2_s128_h32_kv8_d128", batch_size=2, seq_len=128, n_heads=32, n_kv_heads=8, head_dim=128
    ),
]


def _update_paged_kv_cache_torch(k, v, batch_indices, positions, kv_cache, kv_indices, kv_indptr):
    """Scatter flat [num_tokens, n_kv_heads, head_dim] K/V into the HND paged cache.

    Setup-only helper (not part of either timed implementation); mirrors
    update_paged_kv_cache from the PR so the cache the kernel reads holds exactly the
    K/V the PyTorch reference consumes.
    """
    page_size = kv_cache.shape[3]
    page_idx_in_seq = positions // page_size
    offset_in_page = positions % page_size
    page_start = kv_indptr[batch_indices.long()]
    physical_page = kv_indices[(page_start + page_idx_in_seq).long()].long()
    kv_cache[physical_page, 0, :, offset_in_page.long(), :] = k
    kv_cache[physical_page, 1, :, offset_in_page.long(), :] = v


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    b = workload.batch_size
    seq_len = workload.seq_len
    n_heads = workload.n_heads
    n_kv_heads = workload.n_kv_heads
    head_dim = workload.head_dim
    page_size = workload.page_size

    num_pages_per_seq = (seq_len + page_size - 1) // page_size
    num_blocks = b * num_pages_per_seq + 5
    total_tokens = b * seq_len

    dtype = torch.float16
    q = torch.randn(total_tokens, n_heads, head_dim, dtype=dtype, device=device)
    k = torch.randn(total_tokens, n_kv_heads, head_dim, dtype=dtype, device=device)
    v = torch.randn(total_tokens, n_kv_heads, head_dim, dtype=dtype, device=device)

    qo_indptr = torch.arange(0, (b + 1) * seq_len, seq_len, dtype=torch.int32, device=device)[
        : b + 1
    ]
    kv_indptr = torch.arange(
        0, (b + 1) * num_pages_per_seq, num_pages_per_seq, dtype=torch.int32, device=device
    )[: b + 1]
    kv_indices = torch.arange(0, b * num_pages_per_seq, dtype=torch.int32, device=device)
    last_token_in_page = seq_len % page_size
    kv_last_page_len = torch.full(
        (b,),
        last_token_in_page if last_token_in_page > 0 else page_size,
        dtype=torch.int32,
        device=device,
    )
    seq_len_with_cache = torch.full((b,), seq_len, dtype=torch.int32, device=device)

    batch_indices = torch.repeat_interleave(
        torch.arange(b, device=device, dtype=torch.int32), seq_len
    )
    positions = torch.tile(torch.arange(seq_len, device=device, dtype=torch.int32), (b,))

    kv_cache = torch.zeros(
        num_blocks, 2, n_kv_heads, page_size, head_dim, dtype=dtype, device=device
    )
    _update_paged_kv_cache_torch(
        k, v, batch_indices, positions, kv_cache, kv_indices, kv_indptr
    )

    return {
        "q": q,
        "k": k,
        "v": v,
        "kv_cache": kv_cache,
        "qo_indptr": qo_indptr,
        "kv_indptr": kv_indptr,
        "kv_indices": kv_indices,
        "kv_last_page_len": kv_last_page_len,
        "seq_len_with_cache": seq_len_with_cache,
        "sm_scale": 1.0 / math.sqrt(head_dim),
    }
