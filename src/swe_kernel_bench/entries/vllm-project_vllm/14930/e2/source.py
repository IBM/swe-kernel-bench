# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

from typing import Optional

import torch

INVALID_TOKEN_ID = -1


def _create_greedy_token_probs(
    token_ids: torch.Tensor,
    vocab_size: int,
    out_device: torch.device,
) -> torch.Tensor:
    batch_size, num_tokens = token_ids.shape

    token_probs = torch.zeros(batch_size,
                              num_tokens,
                              vocab_size,
                              dtype=torch.float,
                              device=out_device)

    # Ignore INVALID_TOKEN_ID.
    valid_mask = (token_ids != INVALID_TOKEN_ID)
    valid_indices = token_ids.clone()
    valid_indices[~valid_mask] = 0

    token_probs.scatter_(dim=2,
                         index=valid_indices.unsqueeze(-1),
                         src=valid_mask.unsqueeze(-1).float())

    return token_probs


def random_sample(
    probs: torch.Tensor,
    q: torch.Tensor,
) -> torch.Tensor:
    """Randomly sample from the probabilities.

    We use this function instead of torch.multinomial because torch.multinomial
    causes CPU-GPU synchronization.
    """
    return probs.div_(q).argmax(dim=-1).view(-1)


def source_impl(
    *,
    # [batch_size, max_spec_len]
    draft_token_ids_2d: torch.Tensor,
    # [batch_size, max_spec_len, vocab_size] or None
    draft_probs_3d: Optional[torch.Tensor],
    # [batch_size, max_spec_len + 1, vocab_size]
    target_probs_3d: torch.Tensor,
    # [batch_size, max_spec_len]
    valid_mask: torch.Tensor,
    # [batch_size, max_spec_len]
    flat_index: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_probs: Optional[torch.Tensor],
    target_probs: torch.Tensor,
    cu_num_draft_tokens: torch.Tensor,
    num_draft_tokens: list[int],
    max_spec_len: int,
    q: torch.Tensor,  # [batch_size, vocab_size]
) -> torch.Tensor:
    batch_size = draft_token_ids_2d.shape[0]
    vocab_size = target_probs_3d.shape[-1]

    if draft_probs_3d is None:
        # Create one-hot tensor for draft token ids.
        # This is used for ngram where we don't have draft_probs.
        draft_probs_3d = _create_greedy_token_probs(draft_token_ids_2d,
                                                    vocab_size,
                                                    target_probs_3d.device)

    # Adjust the distribution for the recovered tokens.
    # Clamp the bonus probabilities to the smallest positive normal
    # value representable by float32.
    bonus_prob = torch.clamp(target_probs_3d[:, :-1, :] - draft_probs_3d,
                             min=torch.finfo(torch.float32).tiny)
    normalized_bonus_prob = bonus_prob / bonus_prob.sum(dim=-1, keepdim=True)

    # Sample recovered token ids.
    recovered_token_ids = random_sample(
        normalized_bonus_prob,
        q.unsqueeze(1).expand(batch_size, max_spec_len, vocab_size),
    ).reshape(batch_size, max_spec_len)

    # Scatter the per-(request, position) results back into the flat
    # [num_tokens] layout used for the comparison.
    out = torch.empty_like(draft_token_ids)
    out.scatter_(0, flat_index[valid_mask].to(torch.int64),
                 recovered_token_ids[valid_mask].to(out.dtype))
    return out
