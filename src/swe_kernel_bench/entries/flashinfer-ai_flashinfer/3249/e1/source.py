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

"""Reference multi-LoRA MoE expand: LoRA-B projection with routing weights."""

from typing import List

import torch


def source_impl(
    *,
    shrink_out: torch.Tensor,  # [num_slices, num_pairs, rank]
    lora_b_weights: List[torch.Tensor],  # each [max_loras, num_experts, feat_out, rank]
    sorted_token_ids: torch.Tensor,  # [num_pairs]
    expert_ids: torch.Tensor,  # [num_pairs]
    topk_weights: torch.Tensor,  # [num_pairs], float32
    lora_indices: torch.Tensor,  # [num_tokens]
    slice_start_loc: torch.Tensor,  # [num_slices], int64
    w_ptr: torch.Tensor,  # [num_slices, num_experts] int64 pointer table
    lora_stride: int,
    num_tokens: int,
) -> torch.Tensor:
    """For each (token, expert) pair, compute shrink_out @ lora_b^T * topk_weight.

    Returns: [num_tokens, total_feat_out] float32
    """
    num_slices = len(lora_b_weights)
    num_pairs = sorted_token_ids.size(0)
    device = shrink_out.device

    feat_out_per_slice = [lora_b_weights[s].size(2) for s in range(num_slices)]
    total_feat_out = sum(feat_out_per_slice)

    y = torch.zeros(num_tokens, total_feat_out, dtype=torch.float32, device=device)

    for pair_idx in range(num_pairs):
        token_idx = sorted_token_ids[pair_idx].item()
        if token_idx < 0 or token_idx >= num_tokens:
            continue
        lora_id = lora_indices[token_idx].item()
        if lora_id < 0:
            continue
        expert_id = expert_ids[pair_idx].item()
        topk_w = topk_weights[pair_idx].item()

        col_offset = 0
        for s in range(num_slices):
            # lora_b shape: [max_loras, num_experts, feat_out, rank]
            w_b = lora_b_weights[s][lora_id, expert_id]  # [feat_out, rank]
            x_s = shrink_out[s, pair_idx]  # [rank]
            # y[token, col_offset:col_offset+feat_out] += topk_w * (x_s @ w_b^T)
            y[token_idx, col_offset : col_offset + feat_out_per_slice[s]] += topk_w * (
                x_s @ w_b.t()
            )
            col_offset += feat_out_per_slice[s]

    return y
