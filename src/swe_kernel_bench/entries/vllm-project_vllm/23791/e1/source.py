# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

from typing import Optional

import torch


def source_impl(
    *,
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    batch_size: int,
    seq_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather the paged cache blocks of every sequence into ``dst``.

    ``src_cache`` is [NUM_BLOCKS, BLOCK_SIZE, ENTRY_SIZE], ``dst`` is
    [TOT_TOKENS, ENTRY_SIZE] and ``cu_seq_lens`` holds the cumulative token counts
    of the batch. ``seq_starts``, when given, offsets the first slot of each sequence.
    """
    block_size = src_cache.size(1)

    seq_len_tensor = cu_seq_lens[1:] - cu_seq_lens[:-1]
    if seq_starts is None:
        start_tensor = torch.zeros_like(seq_len_tensor)
    else:
        start_tensor = seq_starts
    tot_blocks_tensor = (start_tensor + seq_len_tensor + block_size - 1) // block_size

    gathered_batches = []
    for b in range(batch_size):
        s = int(seq_len_tensor[b])
        if s == 0:
            continue
        start = int(start_tensor[b])
        first = start // block_size
        tot = int(tot_blocks_tensor[b])
        blocks = block_table[b, first:tot].tolist()

        # The first block starts part-way in when the sequence does not begin on a
        # block boundary, and the last block is only filled up to the sequence end.
        gathered_rows = []
        head = start - first * block_size
        gathered_rows.append(src_cache[blocks[0], head:, :])
        for i in range(1, len(blocks) - 1):
            gathered_rows.append(src_cache[blocks[i]])
        if len(blocks) > 1:
            remaining = start + s - (tot - 1) * block_size
            gathered_rows.append(src_cache[blocks[-1], :remaining, :])

        gathered_batches.append(torch.cat(gathered_rows, dim=0)[:s])

    if gathered_batches:
        dst.copy_(torch.cat(gathered_batches, dim=0))
    return dst
