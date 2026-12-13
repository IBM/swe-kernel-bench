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

"""Paged decode attention reference: gather the paged KV cache, then PyTorch SDPA."""

import torch


def source_impl(
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Single-token decode attention over a paged KV cache.

    Args:
        q: Query tensor [batch_size, n_heads, head_dim]
        kv_cache: Combined cache [num_blocks, 2, n_kv_heads, page_size, head_dim]
        kv_indices: Physical page indices (flattened)
        kv_indptr: Cumulative page counts [batch_size + 1]
        kv_last_page_len: Valid tokens in last page [batch_size]
        sm_scale: Softmax scale factor

    Returns:
        Output tensor [batch_size, n_heads, head_dim]
    """
    batch_size, n_heads, head_dim = q.shape
    _, _, n_kv_heads, page_size, _ = kv_cache.shape
    head_ratio = n_heads // n_kv_heads
    device = q.device

    num_pages = kv_indptr[1:] - kv_indptr[:-1]  # [batch_size]
    max_pages = int(num_pages.max().item()) if batch_size > 0 else 0
    seq_len = max_pages * page_size

    # Gather the paged cache into dense [B, n_kv_heads, seq_len, head_dim] tensors.
    page_slot = torch.arange(max_pages, device=device, dtype=kv_indptr.dtype)
    page_valid = page_slot[None, :] < num_pages[:, None]  # [B, max_pages]
    gather_idx = torch.where(
        page_valid, kv_indptr[:-1, None] + page_slot[None, :], torch.zeros_like(page_slot[None, :])
    )
    physical_pages = kv_indices[gather_idx.reshape(-1).long()].long()  # [B * max_pages]

    pages = kv_cache[physical_pages]  # [B * max_pages, 2, n_kv_heads, page_size, head_dim]
    pages = pages.reshape(batch_size, max_pages, 2, n_kv_heads, page_size, head_dim)
    # -> [B, 2, n_kv_heads, max_pages * page_size, head_dim]
    pages = pages.permute(0, 2, 3, 1, 4, 5).reshape(
        batch_size, 2, n_kv_heads, seq_len, head_dim
    )
    k_dense = pages[:, 0]
    v_dense = pages[:, 1]

    # Mask out cache slots past the end of each sequence.
    token_pos = torch.arange(seq_len, device=device)
    lengths = (num_pages - 1) * page_size + kv_last_page_len.to(num_pages.dtype)  # [B]
    valid = token_pos[None, :] < lengths[:, None].to(token_pos.dtype)  # [B, seq_len]

    q_ref = q.unsqueeze(2)  # [B, n_heads, 1, head_dim]
    k_ref = k_dense
    v_ref = v_dense

    # Handle GQA by expanding K, V
    if head_ratio > 1:
        k_ref = k_ref.repeat_interleave(head_ratio, dim=1)
        v_ref = v_ref.repeat_interleave(head_ratio, dim=1)

    attn_mask = valid[:, None, None, :].expand(batch_size, n_heads, 1, seq_len)

    output_ref = torch.nn.functional.scaled_dot_product_attention(
        q_ref, k_ref, v_ref, attn_mask=attn_mask, scale=sm_scale, is_causal=False
    )
    return output_ref.squeeze(2)  # [B, n_heads, head_dim]
