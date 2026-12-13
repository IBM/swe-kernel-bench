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

"""Causal context/prefill attention reference using PyTorch scaled_dot_product_attention."""

import torch


def source_impl(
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
    total_tokens, n_heads, head_dim = q.shape
    n_kv_heads = k.shape[1]
    batch_size = qo_indptr.shape[0] - 1
    seq_len = total_tokens // batch_size

    q_ref = q.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2)
    k_ref = k.view(batch_size, seq_len, n_kv_heads, head_dim).transpose(1, 2)
    v_ref = v.view(batch_size, seq_len, n_kv_heads, head_dim).transpose(1, 2)

    head_ratio = n_heads // n_kv_heads
    if head_ratio > 1:
        k_ref = k_ref.repeat_interleave(head_ratio, dim=1)
        v_ref = v_ref.repeat_interleave(head_ratio, dim=1)

    output = torch.nn.functional.scaled_dot_product_attention(
        q_ref, k_ref, v_ref, scale=sm_scale, is_causal=True
    )
    return output.transpose(1, 2).reshape(total_tokens, n_heads, head_dim)
