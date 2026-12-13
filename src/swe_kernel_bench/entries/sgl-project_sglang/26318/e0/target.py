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

"""Fused Triton pack kernel for the varlen mask path.

Gathers Q/K/V at valid positions into packed ``[total_valid, H, D]`` tensors with
a single kernel launch.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


@triton.jit
def _fused_pack_qkv_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Q_unpad_ptr,
    K_unpad_ptr,
    V_unpad_ptr,
    indices_ptr,
    HD,  # H * D, flattened feature dim
    src_row_stride,  # stride between rows in Q/K/V (B*S row -> next row)
    dst_row_stride,  # stride in Q_unpad/K_unpad/V_unpad
    BLOCK_HD: tl.constexpr,
):
    """One program per packed row; copies Q[src], K[src], V[src] to dst row."""
    out_row = tl.program_id(0)
    src_row = tl.load(indices_ptr + out_row).to(tl.int64)

    cols = tl.arange(0, BLOCK_HD)
    col_mask = cols < HD

    src_offset = src_row * src_row_stride + cols
    dst_offset = out_row * dst_row_stride + cols

    q_val = tl.load(Q_ptr + src_offset, mask=col_mask)
    k_val = tl.load(K_ptr + src_offset, mask=col_mask)
    v_val = tl.load(V_ptr + src_offset, mask=col_mask)

    tl.store(Q_unpad_ptr + dst_offset, q_val, mask=col_mask)
    tl.store(K_unpad_ptr + dst_offset, k_val, mask=col_mask)
    tl.store(V_unpad_ptr + dst_offset, v_val, mask=col_mask)


def fused_pack_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``[B, S, H, D]`` Q/K/V at ``indices`` into ``[total_valid, H, D]``.

    ``indices`` is the int64 flat ``B*S`` position for each kept token.
    Non-contiguous inputs are made contiguous internally.
    """
    assert q.shape == k.shape == v.shape, "Q/K/V must share shape"
    assert q.dtype == k.dtype == v.dtype, "Q/K/V must share dtype"
    assert q.dim() == 4, "Q/K/V must be [B, S, H, D]"
    assert indices.dtype in (torch.int32, torch.int64)
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    bs, seq, num_heads, head_dim = q.shape
    hd = num_heads * head_dim
    n_valid = indices.shape[0]

    if n_valid == 0:
        return (
            q.new_empty(0, num_heads, head_dim),
            k.new_empty(0, num_heads, head_dim),
            v.new_empty(0, num_heads, head_dim),
        )

    block_hd = triton.next_power_of_2(hd)
    q_flat = q.view(bs * seq, hd)
    k_flat = k.view(bs * seq, hd)
    v_flat = v.view(bs * seq, hd)
    q_unpad = torch.empty(n_valid, hd, dtype=q.dtype, device=q.device)
    k_unpad = torch.empty(n_valid, hd, dtype=k.dtype, device=k.device)
    v_unpad = torch.empty(n_valid, hd, dtype=v.dtype, device=v.device)

    with torch.get_device_module().device(q.device):
        _fused_pack_qkv_kernel[(n_valid,)](
            q_flat,
            k_flat,
            v_flat,
            q_unpad,
            k_unpad,
            v_unpad,
            indices,
            hd,
            q_flat.stride(0),
            q_unpad.stride(0),
            BLOCK_HD=block_hd,
        )

    return (
        q_unpad.view(n_valid, num_heads, head_dim),
        k_unpad.view(n_valid, num_heads, head_dim),
        v_unpad.view(n_valid, num_heads, head_dim),
    )


def optimized_impl(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return fused_pack_qkv(q, k, v, indices)
