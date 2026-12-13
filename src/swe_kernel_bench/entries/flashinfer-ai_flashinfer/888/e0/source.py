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

import torch


def source_impl(
    *,
    append_ckv: torch.Tensor,
    append_kpe: torch.Tensor,
    batch_indices: torch.Tensor,
    positions: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_last_page_len: torch.Tensor,
):
    """Append ragged compressed-kv / k-pe rows into paged MLA caches.

    ckv_cache: [num_pages, page_size, ckv_dim], kpe_cache: [num_pages, page_size, kpe_dim]
    """
    page_size = ckv_cache.shape[1]
    ckv_dim = ckv_cache.shape[2]
    kpe_dim = kpe_cache.shape[2]

    batch_indices = batch_indices.long()
    positions = positions.long()

    page_slot = kv_indices[kv_indptr[batch_indices] + positions // page_size].long()
    entry_idx = positions % page_size
    flat_idx = page_slot * page_size + entry_idx

    ckv_flat = ckv_cache.view(-1, ckv_dim)
    kpe_flat = kpe_cache.view(-1, kpe_dim)
    ckv_flat.index_copy_(0, flat_idx, append_ckv)
    kpe_flat.index_copy_(0, flat_idx, append_kpe)

    return ckv_cache, kpe_cache
