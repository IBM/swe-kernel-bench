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

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_scatter_to_padded_kernel(
    Out_unpad_ptr,
    Out_padded_ptr,
    inv_indices_ptr,  # [B*S]: pack idx for valid row, -1 for invalid
    HD,
    src_row_stride,
    dst_row_stride,
    BLOCK_HD: tl.constexpr,
):
    """One program per padded row; writes from pack or zeros."""
    pad_row = tl.program_id(0)
    inv_idx = tl.load(inv_indices_ptr + pad_row).to(tl.int64)

    cols = tl.arange(0, BLOCK_HD)
    col_mask = cols < HD
    valid = inv_idx >= 0

    safe_idx = tl.where(valid, inv_idx, 0)
    src_offset = safe_idx * src_row_stride + cols
    dst_offset = pad_row * dst_row_stride + cols

    val = tl.load(Out_unpad_ptr + src_offset, mask=col_mask & valid, other=0.0)
    tl.store(Out_padded_ptr + dst_offset, val, mask=col_mask)


def fused_scatter_to_padded(
    out_unpad: torch.Tensor,
    inv_indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
) -> torch.Tensor:
    """Scatter packed varlen output back to ``[B, S, H, D]`` with zero padding.

    ``inv_indices`` is ``[B*S]`` giving the pack row index for each padded
    position (``-1`` for padding). Non-contiguous ``out_unpad`` is made contiguous.
    """
    assert out_unpad.dim() == 3, "out_unpad must be [total_valid, H, D]"
    assert inv_indices.shape == (batch_size * seqlen,)
    assert inv_indices.dtype in (torch.int32, torch.int64)
    out_unpad = out_unpad.contiguous()
    _, num_heads, head_dim = out_unpad.shape
    hd = num_heads * head_dim
    block_hd = triton.next_power_of_2(hd)

    out_padded = torch.empty(
        batch_size * seqlen, hd, dtype=out_unpad.dtype, device=out_unpad.device
    )
    out_unpad_flat = out_unpad.view(-1, hd)

    with torch.get_device_module().device(out_unpad.device):
        _fused_scatter_to_padded_kernel[(batch_size * seqlen,)](
            out_unpad_flat,
            out_padded,
            inv_indices,
            hd,
            out_unpad_flat.stride(0),
            out_padded.stride(0),
            BLOCK_HD=block_hd,
        )

    return out_padded.view(batch_size, seqlen, num_heads, head_dim)


def optimized_impl(
    *,
    out_unpad: torch.Tensor,
    indices: torch.Tensor,
    inv_indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
) -> torch.Tensor:
    return fused_scatter_to_padded(out_unpad, inv_indices, batch_size, seqlen)
