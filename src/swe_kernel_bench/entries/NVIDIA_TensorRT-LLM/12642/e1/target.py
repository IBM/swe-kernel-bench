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

"""Context/prefill attention with a combined HND paged KV cache, in Triton.

KV cache layout: [num_blocks, 2, num_kv_heads, page_size, head_dim]
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"Q_BLOCK": 64}, num_stages=2, num_warps=2),
        triton.Config({"Q_BLOCK": 64}, num_stages=2, num_warps=4),
        triton.Config({"Q_BLOCK": 64}, num_stages=4, num_warps=4),
        triton.Config({"Q_BLOCK": 128}, num_stages=2, num_warps=4),
        triton.Config({"Q_BLOCK": 128}, num_stages=2, num_warps=8),
        triton.Config({"Q_BLOCK": 128}, num_stages=3, num_warps=8),
    ],
    key=["HEAD_DIM", "PAGE_SIZE"],
)
@triton.jit
def _paged_context_kernel(
    # Inputs
    q_ptr,
    kv_cache_ptr,
    # Metadata
    qo_indptr_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    kv_last_page_len_ptr,
    seq_len_with_cache_ptr,
    # Output
    o_ptr,
    # Strides
    q_stride_token: tl.constexpr,
    q_stride_head: tl.constexpr,
    o_stride_token: tl.constexpr,
    o_stride_head: tl.constexpr,
    cache_stride_block: tl.constexpr,
    cache_stride_kv: tl.constexpr,
    cache_stride_head: tl.constexpr,
    cache_stride_token: tl.constexpr,
    # Autotuned
    Q_BLOCK: tl.constexpr,
    # Constants
    SM_SCALE: tl.constexpr,
    N_HEADS: tl.constexpr,
    N_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Context/prefill attention with paged KV cache, causal skip, and page-aligned iteration.

    Grid: (num_seq, n_heads, num_q_blocks)

    Optimizations:
    - Page-aligned iteration: 1 scalar page table load per page, no div/mod,
      contiguous KV memory access within each page.
    - Causal skip: pages entirely beyond the last Q position are skipped,
      saving ~50% of KV loads on average for causal attention.
    - Autotuned Q_BLOCK, num_stages, num_warps for best tile/pipeline config.
    """
    batch_id = tl.program_id(axis=0)
    head_id = tl.program_id(axis=1)
    q_block_id = tl.program_id(axis=2)

    HEAD_RATIO: tl.constexpr = N_HEADS // N_KV_HEADS
    kv_head_id = head_id // HEAD_RATIO

    q_start = tl.load(qo_indptr_ptr + batch_id)
    q_end = tl.load(qo_indptr_ptr + batch_id + 1)
    q_len = q_end - q_start

    kv_page_start = tl.load(kv_indptr_ptr + batch_id)
    kv_page_end = tl.load(kv_indptr_ptr + batch_id + 1)
    num_kv_pages = kv_page_end - kv_page_start
    total_kv_len = tl.load(seq_len_with_cache_ptr + batch_id)

    cache_len = total_kv_len - q_len

    q_block_start = q_block_id * Q_BLOCK
    q_offsets = q_block_start + tl.arange(0, Q_BLOCK)
    q_mask = q_offsets < q_len

    if tl.sum(q_mask.to(tl.int32)) == 0:
        return

    dhead_offsets = tl.arange(0, HEAD_DIM)
    q_load_offsets = (
        (q_start + q_offsets[:, None]) * q_stride_token
        + head_id * q_stride_head
        + dhead_offsets[None, :]
    )
    q_load_mask = q_mask[:, None]
    q = tl.load(q_ptr + q_load_offsets, mask=q_load_mask, other=0.0)

    acc = tl.zeros([Q_BLOCK, HEAD_DIM], dtype=tl.float32)
    m_i = tl.zeros([Q_BLOCK], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([Q_BLOCK], dtype=tl.float32)

    page_offsets = tl.arange(0, PAGE_SIZE)

    # Two-phase page loop:
    # Phase 1 (full pages): pages entirely before the first Q position need no causal mask.
    #   First Q position in KV coords = q_block_start + cache_len.
    #   A page ending at (page_idx+1)*PAGE_SIZE - 1 is fully attended if that's <= first Q pos.
    # Phase 2 (boundary pages): remaining pages up to last Q position need causal masking.
    first_q_kv_pos = q_block_start + cache_len
    max_q_pos = q_block_start + Q_BLOCK - 1 + cache_len

    # Number of full pages (all tokens in these pages are attended by all Q tokens)
    num_full_pages = first_q_kv_pos // PAGE_SIZE

    # Check if this is a full Q block (no q_mask needed)
    is_full_q_block = (q_block_start + Q_BLOCK) <= q_len

    # Phase 1: Full pages — no causal mask, no validity mask
    # Process one page at a time with a clean inner loop
    kv_head_offset = kv_head_id * cache_stride_head
    local_kv = page_offsets[:, None] * cache_stride_token + dhead_offsets[None, :]

    for page_idx in range(num_full_pages):
        physical_page = tl.load(kv_indices_ptr + kv_page_start + page_idx)

        # Use int64 to avoid overflow when physical_page * stride > 2^31
        page_base = physical_page.to(tl.int64) * cache_stride_block + kv_head_offset
        k_block_ptr = tl.make_block_ptr(
            base=kv_cache_ptr + page_base,
            shape=(PAGE_SIZE, HEAD_DIM),
            strides=(cache_stride_token, 1),
            offsets=(0, 0),
            block_shape=(PAGE_SIZE, HEAD_DIM),
            order=(1, 0),
        )
        v_block_ptr = tl.make_block_ptr(
            base=kv_cache_ptr + page_base + cache_stride_kv,
            shape=(PAGE_SIZE, HEAD_DIM),
            strides=(cache_stride_token, 1),
            offsets=(0, 0),
            block_shape=(PAGE_SIZE, HEAD_DIM),
            order=(1, 0),
        )
        k = tl.load(k_block_ptr)
        v = tl.load(v_block_ptr)

        qk = tl.dot(q, tl.trans(k)) * SM_SCALE

        if not is_full_q_block:
            qk = tl.where(q_mask[:, None], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_i_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_i_new)
        p = tl.exp(qk - m_i_new[:, None])
        acc = tl.dot(p.to(v.dtype), v, acc=acc * alpha[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_i_new

    # Phase 2: Boundary pages — need causal mask and validity mask
    # Pre-compute q_positions outside loop (invariant across pages)
    q_positions_2d = q_offsets[:, None] + cache_len

    for page_idx in range(num_full_pages, num_kv_pages):
        kv_base_pos = page_idx * PAGE_SIZE

        # Causal skip: if entire page is beyond last Q position, skip it.
        if kv_base_pos <= max_q_pos:
            physical_page = tl.load(kv_indices_ptr + kv_page_start + page_idx)
            valid_tokens = tl.minimum(PAGE_SIZE, total_kv_len - kv_base_pos)
            page_mask = page_offsets < valid_tokens

            # Use int64 to avoid overflow when physical_page * stride > 2^31
            page_base = physical_page.to(tl.int64) * cache_stride_block + kv_head_offset
            page_mask_2d = page_mask[:, None]
            k = tl.load(kv_cache_ptr + page_base + local_kv, mask=page_mask_2d, other=0.0)
            v = tl.load(
                kv_cache_ptr + page_base + local_kv + cache_stride_kv,
                mask=page_mask_2d,
                other=0.0,
            )

            qk = tl.dot(q, tl.trans(k)) * SM_SCALE
            kv_positions = kv_base_pos + page_offsets[None, :]
            causal_mask = q_positions_2d >= kv_positions
            full_mask = q_mask[:, None] & causal_mask & page_mask[None, :]
            qk = tl.where(full_mask, qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_i_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_i_new)
            p = tl.exp(qk - m_i_new[:, None])
            acc = tl.dot(p.to(v.dtype), v, acc=acc * alpha[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_i_new

    l_i = tl.where(l_i == 0.0, 1.0, l_i)
    o = acc / l_i[:, None]
    o_store_offsets = (
        (q_start + q_offsets[:, None]) * o_stride_token
        + head_id * o_stride_head
        + dhead_offsets[None, :]
    )
    tl.store(o_ptr + o_store_offsets, o, mask=q_load_mask)


def triton_paged_context(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    seq_len_with_cache: torch.Tensor,
    sm_scale: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Context/prefill attention with paged KV cache."""
    total_tokens, n_heads, head_dim = q.shape
    _, _, n_kv_heads, page_size, _ = kv_cache.shape
    num_seq = qo_indptr.shape[0] - 1

    output = out if out is not None else torch.empty_like(q)

    if num_seq == 0 or total_tokens == 0:
        return output

    # Compute max_q_len without GPU sync for single-sequence batches (most common
    # in serving). For multi-sequence batches, we must use .item() because
    # total_tokens // num_seq gives the average, not the max — variable-length
    # sequences can produce wrong results (under-launched Q blocks or wrong SDPA reshape).
    if num_seq == 1:
        max_q_len = total_tokens
    else:
        q_lens = qo_indptr[1:] - qo_indptr[:-1]
        max_q_len = int(q_lens.max().item())

    def grid_paged(meta):
        q_block = meta["Q_BLOCK"]
        num_q_blocks = (max_q_len + q_block - 1) // q_block
        return (num_seq, n_heads, num_q_blocks)

    _paged_context_kernel[grid_paged](
        q,
        kv_cache,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        seq_len_with_cache,
        output,
        q.stride(0),
        q.stride(1),
        output.stride(0),
        output.stride(1),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        kv_cache.stride(3),
        SM_SCALE=sm_scale,
        N_HEADS=n_heads,
        N_KV_HEADS=n_kv_heads,
        HEAD_DIM=head_dim,
        PAGE_SIZE=page_size,
    )

    return output


def optimized_impl(
    *,
    q,
    k,
    v,
    kv_cache,
    qo_indptr,
    kv_indptr,
    kv_indices,
    kv_last_page_len,
    seq_len_with_cache,
    sm_scale,
):
    return triton_paged_context(
        q,
        kv_cache,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        seq_len_with_cache,
        sm_scale,
    )
