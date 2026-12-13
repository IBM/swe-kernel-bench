# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Greedy rejection sampling for speculative decoding."""

from typing import Optional

import torch
from torch.nn.utils.rnn import pad_sequence

INVALID_TOKEN_ID = -1


def _convert_2d_probs(
        probs: torch.Tensor,  # [num_total_tokens, vocab_size]
        sample_lens: list[int]) -> torch.Tensor:
    """
        Converts a 2D tensor of probabilities to a 3D tensor with padding.
        [num_total_tokens, vocab_size] ->
            [batch_size, max_spec_len + 1, vocab_size]
    """
    cumulative_lens = torch.cumsum(torch.tensor(sample_lens,
                                                device=probs.device),
                                   dim=0)
    split_indices = cumulative_lens[:-1].tolist()  # Exclude last index

    # Split into chunks without loops
    chunks = torch.tensor_split(probs, split_indices, dim=0)

    # Pad all sequences to maximum length
    padded_probs = pad_sequence(chunks, batch_first=True, padding_value=0.0)
    return padded_probs


def source_impl(
    *,
    # [batch_size][num_draft_tokens_of_request]
    draft_token_ids_list: list[list[int]],
    # [num_tokens]
    draft_token_ids: torch.Tensor,
    # [batch_size]
    num_draft_tokens: list[int],
    max_spec_len: int,
    # [batch_size]
    cu_num_draft_tokens: torch.Tensor,
    # [num_tokens, vocab_size]
    target_probs: torch.Tensor,
    # [num_tokens + batch_size, vocab_size]
    flat_target_probs: torch.Tensor,
    # [batch_size]
    bonus_token_ids: torch.Tensor,
    draft_probs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # NOTE: The following input preparationg can be moved
    # to the model runner with a persistent manner for better
    # performance.
    # Convert draft token IDs to a tensor, split by sample_lens, then pad.
    draft_token_ids_tensors = [
        torch.tensor(x, dtype=int, device='cpu') for x in draft_token_ids_list
    ]
    draft_token_ids_tensor = pad_sequence(draft_token_ids_tensors,
                                          batch_first=True,
                                          padding_value=INVALID_TOKEN_ID)

    # NOTE: CPU <-> GPU synchronization happens here.
    draft_token_ids_tensor = draft_token_ids_tensor.to(
        flat_target_probs.device)

    sample_lens = [len(x) + 1 for x in draft_token_ids_tensors]
    padded_target_probs = _convert_2d_probs(flat_target_probs, sample_lens)

    # Add 1 to include the 'bonus' token.
    # Produce a mask that remains 1 (True) until the first
    # mismatch (cumprod turns 0 after a mismatch).
    target_token_ids_tensor = padded_target_probs.argmax(dim=-1)
    accept_mask = (target_token_ids_tensor[:, :-1] ==
                   draft_token_ids_tensor).cumprod(dim=1)

    # Identify valid positions (non-padding).
    valid_mask = target_token_ids_tensor != INVALID_TOKEN_ID
    # Generate mask with bonus token.
    generate_mask = torch.cat([
        accept_mask,
        torch.zeros(accept_mask.size(0), 1, device=accept_mask.device)
    ],
                              dim=1).to(torch.bool) & valid_mask
    zeros_mask = (generate_mask == 0)
    first_zero_idx = zeros_mask.float().argmax(dim=1)
    # Figure out which rows actually contain at least one zero.
    rows_with_zero = zeros_mask.any(dim=1)
    # Use indexing to set the first zero in each of those rows to 1.
    generate_mask[rows_with_zero, first_zero_idx[rows_with_zero]] = 1

    output_token_ids = target_token_ids_tensor
    output_token_ids[~generate_mask] = INVALID_TOKEN_ID
    return output_token_ids.to(torch.int32)
