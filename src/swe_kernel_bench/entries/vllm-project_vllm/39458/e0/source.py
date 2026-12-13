# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

import torch


def source_impl(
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

    Each multi-token decode request is expanded into individual single-token
    entries so the kernel always sees next_n=1.

    Returns (seq_lens, block_table, decode_lens).
    """
    decode_seq_lens_buffer = decode_seq_lens_buffer_a
    expanded_block_table_buffer = expanded_block_table_buffer_a
    decode_lens_buffer = decode_lens_buffer_a

    # Assume 4 requests with seq_lens [10, 7, 12, 0] (the final req is
    # padding) and decode_lens [3, 1, 4, 0] in the below example comments.
    # The context lengths are therefore
    # [10-3, 7-1, 12-4, 0-0] = [7, 6, 8, 0].

    # 3 + 1 + 4 + 0 = 8
    actual_expanded = int(decode_lens_cpu.sum().item())

    # Fuse expanded_base and expanded_starts into a single repeat_interleave:
    # seq_len_i = (context_start[b] - query_start_loc[b]) + arange[i] + 1
    # where context_start[b] = seq_lens[b] - decode_lens[b].
    # Example: offsets = [7-0, 6-3, 8-4, 0-8] = [7, 3, 4, -8]
    # expanded_offsets  = [7, 7, 7, 3, 4, 4, 4, 4]
    # result            = [8, 9, 10, 7, 9, 10, 11, 12]
    expanded_offsets = torch.repeat_interleave(
        seq_lens - decode_lens - query_start_loc,
        decode_lens,
        output_size=actual_expanded,
    )

    # [8, 9, 10, 7, 9, 10, 11, 12, ...] where ... is unused buffer space
    decode_seq_lens_buffer[:actual_expanded] = (
        expanded_offsets + arange_buffer[:actual_expanded] + 1
    )
    decode_seq_lens_buffer[actual_expanded:] = 0
    seq_lens = decode_seq_lens_buffer[:num_decode_tokens]

    # Give each of the flattened entries the same block table row as the
    # original request.
    expanded_block_table_buffer[:actual_expanded] = torch.repeat_interleave(
        block_table, decode_lens, dim=0, output_size=actual_expanded
    )
    if actual_expanded < num_decode_tokens:
        expanded_block_table_buffer[actual_expanded:num_decode_tokens, 0] = 0
    block_table = expanded_block_table_buffer[:num_decode_tokens]

    # All reqs now have decode_len=1
    decode_lens_buffer[:num_decode_tokens] = 1
    decode_lens = decode_lens_buffer[:num_decode_tokens]
    return seq_lens, block_table, decode_lens
