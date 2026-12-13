# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

# Reference application of per-LoRA, per-expert LoRA weights inside a FusedMoE layer.

import torch


def source_impl(
    *,
    hidden_states,
    lora_a_stacked,
    lora_b_stacked,
    topk_ids,
    topk_weights,
    token_lora_mapping,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    max_lora_rank,
    top_k_num,
    N,
    block_size_m,
    block_size_n,
    block_size_k,
    group_size_m,
):
    outputs = []
    for i in range(hidden_states.shape[0]):
        lora_idx = token_lora_mapping[i]
        expert_id = topk_ids[i]
        lora_a = lora_a_stacked[0][lora_idx][expert_id]
        lora_b = lora_b_stacked[0][lora_idx][expert_id]
        tensors = [
            hidden_states[i] @ lora_a[x].T @ lora_b[x].T for x in range(top_k_num)
        ]
        outputs.append(torch.stack(tensors, dim=0))
    return torch.stack(outputs, dim=0)
