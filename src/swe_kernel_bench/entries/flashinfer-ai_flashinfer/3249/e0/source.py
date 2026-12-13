# Upstream legal notices.
# Copyright (c) 2024 by FlashInfer team.
#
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

"""LoRA-A shrink projection for MoE routing (PyTorch reference)."""

from typing import List

import torch


def source_impl(
    *,
    x: torch.Tensor,
    lora_a_weights: List[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    lora_indices: torch.Tensor,
    num_experts: int,
    rank: int,
    w_ptr: torch.Tensor,
    lora_stride: int,
) -> torch.Tensor:
    """
    Shrink: for each (token, expert) pair, compute x @ lora_a^T.

    Args:
        x: Input activations [num_tokens, hidden_dim].
        lora_a_weights: One [max_loras, num_experts, rank, hidden_dim] tensor per slice.
        sorted_token_ids: Token index for each pair [num_pairs].
        expert_ids: Expert index for each pair [num_pairs].
        lora_indices: LoRA adapter id per token [num_tokens]; -1 skips the token.
        w_ptr: Per-expert weight pointer table; indexes lora_a_weights directly here.
        lora_stride: Element stride between LoRA adapters; implied by indexing here.

    Returns: [num_slices, num_pairs, rank]
    """
    num_slices = len(lora_a_weights)
    num_pairs = sorted_token_ids.size(0)
    rank = lora_a_weights[0].size(2)
    device = x.device
    dtype = x.dtype

    y = torch.zeros(num_slices, num_pairs, rank, dtype=dtype, device=device)

    for pair_idx in range(num_pairs):
        token_idx = sorted_token_ids[pair_idx].item()
        if token_idx < 0 or token_idx >= x.size(0):
            continue
        lora_id = lora_indices[token_idx].item()
        if lora_id < 0:
            continue
        expert_id = expert_ids[pair_idx].item()
        x_tok = x[token_idx]  # [hidden_dim]

        for s in range(num_slices):
            # lora_a shape: [max_loras, num_experts, rank, hidden_dim]
            w_a = lora_a_weights[s][lora_id, expert_id]  # [rank, hidden_dim]
            # y[s, pair, :] = x_tok @ w_a^T
            y[s, pair_idx] = x_tok @ w_a.t()

    return y
