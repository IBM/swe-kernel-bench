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

"""Scatter packed varlen attention output back to a dense ``[B, S, H, D]`` layout."""

import torch


def source_impl(
    *,
    out_unpad: torch.Tensor,
    indices: torch.Tensor,
    inv_indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
) -> torch.Tensor:
    """Place the packed rows of ``out_unpad`` at ``indices``, zero elsewhere.

    ``indices`` holds the flat ``B*S`` position of each packed row.
    """
    _, num_heads, head_dim = out_unpad.shape
    flat = torch.zeros(
        batch_size * seqlen,
        num_heads,
        head_dim,
        dtype=out_unpad.dtype,
        device=out_unpad.device,
    )
    flat.index_copy_(0, indices, out_unpad)
    return flat.view(batch_size, seqlen, num_heads, head_dim)
