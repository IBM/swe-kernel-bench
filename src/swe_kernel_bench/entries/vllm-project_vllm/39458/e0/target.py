# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_uniform_decode_kernel(
    seq_lens_ptr,
    decode_seq_lens_ptr,
    block_table_ptr,
    block_table_stride,
    expanded_block_table_ptr,
    expanded_bt_stride,
    decode_lens_ptr,
    max_decode_len,
    BLOCK_SIZE: tl.constexpr,
):
    idx = tl.program_id(0)
    req_id = idx // max_decode_len
    local_idx = idx % max_decode_len

    # Compute number of KVs attended to by this token.
    seq_len = tl.load(seq_lens_ptr + req_id)
    per_token_seq_len = seq_len - max_decode_len + local_idx + 1
    tl.store(decode_seq_lens_ptr + idx, per_token_seq_len)

    # Copy block table row.
    src = block_table_ptr + req_id * block_table_stride
    dst = expanded_block_table_ptr + idx * expanded_bt_stride
    for i in tl.range(0, expanded_bt_stride, BLOCK_SIZE):
        off = i + tl.arange(0, BLOCK_SIZE)
        mask = off < expanded_bt_stride
        src_block = tl.load(src + off, mask=mask)
        tl.store(dst + off, src_block, mask=mask)

    # All reqs now have decode_len = 1.
    tl.store(decode_lens_ptr + idx, 1)


def optimized_impl(
    *,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    decode_lens: torch.Tensor,
    decode_lens_cpu: torch.Tensor,
    query_start_loc: torch.Tensor,
    decode_seq_lens_buffer_a: torch.Tensor,
    expanded_block_table_buffer_a: torch.Tensor,
    decode_lens_buffer_a: torch.Tensor,
    decode_seq_lens_buffer_b: torch.Tensor,
    expanded_block_table_buffer_b: torch.Tensor,
    decode_lens_buffer_b: torch.Tensor,
    arange_buffer: torch.Tensor,
    num_decodes: int,
    num_decode_tokens: int,
    max_decode_len: int,
):
    """Expand seq_lens/block_table/decode_lens for the decode kernels.

    Uniform decode lengths: every request decodes max_decode_len tokens.

    Returns (seq_lens, block_table, decode_lens).
    """
    decode_seq_lens_buffer = decode_seq_lens_buffer_b
    expanded_block_table_buffer = expanded_block_table_buffer_b
    decode_lens_buffer = decode_lens_buffer_b

    num_decode_tokens = num_decodes * max_decode_len
    _prepare_uniform_decode_kernel[(num_decode_tokens,)](
        seq_lens,
        decode_seq_lens_buffer,
        block_table,
        block_table.stride(0),
        expanded_block_table_buffer,
        expanded_block_table_buffer.stride(0),
        decode_lens_buffer,
        max_decode_len,
        BLOCK_SIZE=1024,
    )
    decode_seq_lens_buffer[num_decode_tokens:] = 0
    seq_lens = decode_seq_lens_buffer[:num_decode_tokens]
    block_table = expanded_block_table_buffer[:num_decode_tokens]
    decode_lens = decode_lens_buffer[:num_decode_tokens]
    return seq_lens, block_table, decode_lens
