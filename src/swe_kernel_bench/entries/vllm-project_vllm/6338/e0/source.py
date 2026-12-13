# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Advance the decode input tensors by one step.

For each of the first ``num_queries`` rows: write the newly sampled token into
``input_tokens``, increment ``seq_lens``, set ``input_positions`` to the new
last position and recompute the paged-KV ``slot_mapping`` from
``block_tables``.  Rows in ``[num_queries, num_seqs)`` are padding and are left
untouched.
"""

import torch


def source_impl(*, num_seqs: int, num_queries: int, block_size: int,
                input_tokens: torch.Tensor, sampled_token_ids: torch.Tensor,
                input_positions: torch.Tensor, seq_lens: torch.Tensor,
                slot_mapping: torch.Tensor, block_tables: torch.Tensor):
    # Tokens: the sampled token becomes the next input token.
    input_tokens[:num_queries] = sampled_token_ids[:num_queries].view(-1)

    # Sequence lengths grow by one token.
    next_seq_lens = seq_lens[:num_queries] + 1
    seq_lens[:num_queries] = next_seq_lens

    # Positions: the position of the token we are about to run.
    next_input_pos = (next_seq_lens - 1).to(torch.int64)
    input_positions[:num_queries] = next_input_pos

    # Slot mapping: block_number * block_size + block_offset, where the block
    # number is looked up in the sequence's block table.
    block_index = next_input_pos // block_size
    block_offset = next_input_pos % block_size
    block_number = torch.gather(block_tables[:num_queries], 1,
                                block_index.unsqueeze(1)).squeeze(1)
    slot_mapping[:num_queries] = (block_number.to(torch.int64) * block_size +
                                  block_offset)

    return input_tokens, input_positions, seq_lens, slot_mapping
