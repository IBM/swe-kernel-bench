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

from __future__ import annotations

import torch


def source_impl(
    *,
    flat_in: torch.Tensor,
    offsets: torch.Tensor,
    req_pool_indices: torch.Tensor,
    pool_out: torch.Tensor,
) -> torch.Tensor:
    """Scatter a flat per-req int64 token sequence into a 2-D int32 pool.

    For each request ``r``, the slice ``flat_in[offsets[r]:offsets[r + 1]]`` is cast to
    int32 and written to ``pool_out[req_pool_indices[r], :write_len]``, where
    ``write_len`` is clamped to the pool's ``max_context_len`` so a long sequence never
    spills into an adjacent row.

    ``pool_out`` is mutated in place and returned.
    """
    bs = int(req_pool_indices.shape[0])
    offsets_host = offsets.detach().cpu().tolist()
    req_pool_indices_host = req_pool_indices.detach().cpu().tolist()
    flat_host = flat_in.detach().cpu()
    pool_max_context_len = int(pool_out.shape[1])

    for r in range(bs):
        start = int(offsets_host[r])
        end = int(offsets_host[r + 1])
        if end <= start:
            continue
        rp = int(req_pool_indices_host[r])
        seg = flat_host[start:end].to(torch.int32)
        write_len = min(int(seg.shape[0]), pool_max_context_len)
        if write_len <= 0:
            continue
        pool_out[rp, :write_len] = seg[:write_len].to(pool_out.device)

    return pool_out
