# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

# Workloads for the FusedMoE LoRA shrink+expand grouped GEMM.
#
# Shapes/dtypes and the tensor construction come from
# tests/lora/test_fused_moe_lora_kernel.py added by vllm-project/vllm#21229.

import random
from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    top_k_num: int
    num_experts: int
    max_loras: int
    N: int
    K: int
    max_lora_rank: int
    block_size: int = 16
    num_sequences: int = 10


# test_fused_moe_lora_kernel parametrization:
#   num_tokens=[100], top_k_num=[6, 12], num_experts=[64], max_loras=[4, 6, 16],
#   N=[1408], K=[2048], max_lora_rank=[16, 32, 64], block_size=[16]
FULL_WORKLOADS = [
    Workload(
        "t100_k6_e64_l4_N1408_K2048_r16",
        num_tokens=100, top_k_num=6, num_experts=64, max_loras=4,
        N=1408, K=2048, max_lora_rank=16,
    ),
    Workload(
        "t100_k6_e64_l6_N1408_K2048_r32",
        num_tokens=100, top_k_num=6, num_experts=64, max_loras=6,
        N=1408, K=2048, max_lora_rank=32,
    ),
    Workload(
        "t100_k6_e64_l16_N1408_K2048_r64",
        num_tokens=100, top_k_num=6, num_experts=64, max_loras=16,
        N=1408, K=2048, max_lora_rank=64,
    ),
    Workload(
        "t100_k12_e64_l4_N1408_K2048_r64",
        num_tokens=100, top_k_num=12, num_experts=64, max_loras=4,
        N=1408, K=2048, max_lora_rank=64,
    ),
    Workload(
        "t100_k12_e64_l16_N1408_K2048_r16",
        num_tokens=100, top_k_num=12, num_experts=64, max_loras=16,
        N=1408, K=2048, max_lora_rank=16,
    ),
]

QUICK_WORKLOADS = [
    Workload(
        "t100_k6_e64_l4_N1408_K2048_r16",
        num_tokens=100, top_k_num=6, num_experts=64, max_loras=4,
        N=1408, K=2048, max_lora_rank=16,
    ),
]


def _round_up(x, base):
    return ((x + base - 1) // base) * base


def _ceildiv(x, y):
    return (x + y - 1) // y


def _assign_loras_to_tokens(num_tokens: int, num_sequences: int, max_loras: int):
    """Split tokens into sequences; every token of a sequence shares one LoRA id."""
    assert num_sequences > 0 and max_loras > 0
    assert num_tokens >= num_sequences

    tokens_per_seq = num_tokens // num_sequences
    remainder = num_tokens % num_sequences

    token_lora_mapping = torch.empty(num_tokens, dtype=torch.int32)

    start = 0
    for seq_idx in range(num_sequences):
        end = start + tokens_per_seq + (1 if seq_idx < remainder else 0)
        lora_id = random.randint(0, max_loras - 1)
        token_lora_mapping[start:end] = lora_id
        start = end

    return token_lora_mapping


def _assign_experts_to_tokens(num_tokens: int, num_experts: int, top_k_num: int):
    """top_k_num distinct experts per token, plus per-row normalized weights."""
    assert top_k_num <= num_experts

    expert_indices = torch.empty((num_tokens, top_k_num), dtype=torch.int32)
    for i in range(num_tokens):
        expert_indices[i] = torch.randperm(num_experts)[:top_k_num]

    expert_weights = torch.rand((num_tokens, top_k_num), dtype=torch.float32)
    expert_weights = expert_weights / expert_weights.sum(dim=1, keepdim=True)

    return expert_indices, expert_weights


def _moe_lora_align_block_size(
    topk_ids: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    num_experts: int,
    block_size: int,
    max_loras: int,
):
    """Host-side equivalent of the moe_lora_align_block_size alignment routine.

    For each LoRA id, the flat (token, top-k) slots owned by that LoRA are grouped
    by expert into block_size-aligned regions:
      * sorted_token_ids  -- flat slot index, padded with `numel`
      * expert_ids        -- expert handled by each block, padded with -1
      * num_tokens_post_padded -- total padded slot count per LoRA
    """
    topk_num = topk_ids.shape[1]
    numel = topk_ids.numel()

    max_num_tokens_padded = numel + num_experts * (block_size - 1)
    max_num_tokens_padded = _round_up(max_num_tokens_padded, block_size)
    max_num_m_blocks = _ceildiv(max_num_tokens_padded, block_size)

    sorted_token_ids = torch.full(
        (max_loras, max_num_tokens_padded), numel, dtype=torch.int32
    )
    expert_ids = torch.full((max_loras, max_num_m_blocks), -1, dtype=torch.int32)
    num_tokens_post_padded = torch.zeros((max_loras,), dtype=torch.int32)

    flat_experts = topk_ids.reshape(-1).to(torch.int64).tolist()
    lora_of_slot = [
        int(token_lora_mapping[i // topk_num]) for i in range(numel)
    ]

    for lora_id in range(max_loras):
        buckets = [[] for _ in range(num_experts)]
        for i in range(numel):
            if lora_of_slot[i] == lora_id:
                buckets[flat_experts[i]].append(i)

        cursor = 0
        for expert_id in range(num_experts):
            slots = buckets[expert_id]
            if not slots:
                continue
            padded = _ceildiv(len(slots), block_size) * block_size
            for j, slot in enumerate(slots):
                sorted_token_ids[lora_id, cursor + j] = slot
            for b in range(padded // block_size):
                expert_ids[lora_id, cursor // block_size + b] = expert_id
            cursor += padded
        num_tokens_post_padded[lora_id] = cursor

    return sorted_token_ids, expert_ids, num_tokens_post_padded


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    w = workload

    topk_ids, topk_weights = _assign_experts_to_tokens(
        w.num_tokens, w.num_experts, w.top_k_num
    )
    token_lora_mapping = _assign_loras_to_tokens(
        w.num_tokens, w.num_sequences, w.max_loras
    )

    sorted_token_ids, expert_ids, num_tokens_post_padded = _moe_lora_align_block_size(
        topk_ids, token_lora_mapping, w.num_experts, w.block_size, w.max_loras
    )

    lora_a_stacked = [
        torch.rand(
            (w.max_loras, w.num_experts, w.max_lora_rank, w.K),
            dtype=torch.bfloat16,
            device=device,
        )
    ]
    lora_b_stacked = [
        torch.rand(
            (w.max_loras, w.num_experts, w.N, w.max_lora_rank),
            dtype=torch.bfloat16,
            device=device,
        )
    ]
    hidden_states = torch.rand(
        (w.num_tokens, w.K), dtype=torch.bfloat16, device=device
    )

    return {
        "hidden_states": hidden_states,
        "lora_a_stacked": lora_a_stacked,
        "lora_b_stacked": lora_b_stacked,
        "topk_ids": topk_ids.to(device),
        "topk_weights": topk_weights.to(device),
        "token_lora_mapping": token_lora_mapping.to(device),
        "sorted_token_ids": sorted_token_ids.to(device),
        "expert_ids": expert_ids.to(device),
        "num_tokens_post_padded": num_tokens_post_padded.to(device),
        "max_lora_rank": w.max_lora_rank,
        "top_k_num": w.top_k_num,
        "N": w.N,
        "block_size_m": 16,
        "block_size_n": 32,
        "block_size_k": 64,
        "group_size_m": 1,
    }
