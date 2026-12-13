# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

# Workload definitions and input generation for the fused MoE-LoRA benchmark.

from dataclasses import dataclass

import torch

DTYPE = torch.bfloat16


@dataclass
class Workload:
    name: str
    M: int
    K: int
    N_per_slice: int
    rank: int
    num_experts: int
    top_k: int
    max_loras: int
    num_slices: int
    block_size_m: int


# Model presets and the (M, rank) sweep come from
# benchmarks/kernels/benchmark_fused_moe_lora_one_shot.py in the PR.
_PRESETS = {
    # Mixtral-8x7B style: E=8, top_k=2, hidden=4096, intermediate=14336
    "mixtral": dict(
        K=4096, N_per_slice=7168, num_experts=8, top_k=2,
        max_loras=4, num_slices=2, block_size_m=64,
    ),
    # Qwen3-MoE / DeepSeek-V2 style: E=64, top_k=8, hidden=2048, inter=1408
    "qwen3moe": dict(
        K=2048, N_per_slice=1408, num_experts=64, top_k=8,
        max_loras=4, num_slices=2, block_size_m=64,
    ),
    # GLM-5.1: E=256, top_k=8, hidden=6144, moe_intermediate=2048
    "glm5_1": dict(
        K=6144, N_per_slice=2048, num_experts=256, top_k=8,
        max_loras=4, num_slices=2, block_size_m=64,
    ),
}


def _wl(model: str, M: int, rank: int) -> Workload:
    p = _PRESETS[model]
    return Workload(
        name=f"{model}_M{M}_r{rank}",
        M=M,
        rank=rank,
        **p,
    )


FULL_WORKLOADS = [
    _wl("mixtral", 16, 16),
    _wl("mixtral", 64, 16),
    _wl("mixtral", 256, 32),
    _wl("mixtral", 1024, 32),
    _wl("mixtral", 4096, 64),
    _wl("qwen3moe", 64, 8),
    _wl("qwen3moe", 256, 32),
    _wl("qwen3moe", 1024, 16),
    _wl("qwen3moe", 4096, 64),
    _wl("glm5_1", 256, 32),
    _wl("glm5_1", 1024, 64),
]

QUICK_WORKLOADS = [
    _wl("qwen3moe", 256, 32),
    _wl("mixtral", 64, 16),
]


def _round_up(x: int, base: int) -> int:
    return ((x + base - 1) // base) * base


def _ceildiv(x: int, y: int) -> int:
    return (x + y - 1) // y


def _assign_loras(num_tokens: int, num_sequences: int, max_loras: int) -> torch.Tensor:
    """Split tokens into contiguous sequences; each sequence gets one LoRA id."""
    tokens_per_seq = num_tokens // num_sequences
    rem = num_tokens % num_sequences
    out = torch.empty(num_tokens, dtype=torch.int32)
    start = 0
    for i in range(num_sequences):
        end = start + tokens_per_seq + (1 if i < rem else 0)
        out[start:end] = int(torch.randint(0, max_loras, (1,)).item())
        start = end
    return out


def _assign_experts(num_tokens: int, num_experts: int, top_k: int):
    """top_k distinct experts per token, plus routing weights normalised to 1."""
    expert_indices = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(num_tokens)]
    ).to(torch.int32)
    weights = torch.rand((num_tokens, top_k), dtype=torch.float32)
    weights = weights / weights.sum(dim=1, keepdim=True)
    return expert_indices, weights


def _ceildiv_t(x: torch.Tensor, y: int) -> torch.Tensor:
    return (x + y - 1) // y


def _moe_lora_align_block_size(
    topk_ids: torch.Tensor,  # (M, top_k) int32, cpu
    token_lora_mapping: torch.Tensor,  # (M,) int32, cpu
    lora_ids: torch.Tensor,  # (max_loras + 1,) int32, cpu
    adapter_enabled: torch.Tensor,  # (max_loras + 1,) int32, cpu
    num_experts: int,
    block_size: int,
    max_loras: int,
    max_num_tokens_padded: int,
    max_num_m_blocks: int,
):
    """Reference block-alignment metadata builder.

    For every active LoRA slot, groups that slot's (token, expert) pairs by
    expert into `block_size`-aligned runs, exactly as the fused MoE kernels
    expect:
      * `sorted_token_ids[l]` holds flat (token * top_k + k) indices ordered by
        expert, each expert's run padded up to a multiple of `block_size` and
        the padding / unused tail filled with `numel` (the out-of-range
        sentinel).
      * `expert_ids[l, b]` is the expert owning block `b`, or -1 when unused.
      * `num_tokens_post_padded[l]` is the padded token count for that slot.
    """
    topk_num = topk_ids.shape[1]
    numel = topk_ids.numel()
    flat = topk_ids.reshape(-1).to(torch.int64)

    sorted_token_ids = torch.full(
        (max_loras, max_num_tokens_padded), numel, dtype=torch.int32
    )
    expert_ids = torch.full((max_loras, max_num_m_blocks), -1, dtype=torch.int32)
    num_tokens_post_padded = torch.zeros((max_loras,), dtype=torch.int32)

    for lora_id in lora_ids.tolist():
        if lora_id < 0 or lora_id >= max_loras:
            continue
        if int(adapter_enabled[lora_id].item()) == 0:
            continue

        token_mask = token_lora_mapping == lora_id  # (M,)
        pair_mask = token_mask.repeat_interleave(topk_num)  # (numel,)
        valid = pair_mask & (flat < num_experts)

        counts = torch.bincount(flat[valid], minlength=num_experts)
        padded = _ceildiv_t(counts, block_size) * block_size
        cumsum = torch.zeros(num_experts + 1, dtype=torch.int64)
        cumsum[1:] = torch.cumsum(padded, 0)

        num_tokens_post_padded[lora_id] = int(cumsum[num_experts].item())

        # expert_ids: each expert owns the blocks in
        # [cumsum[e] // block_size, cumsum[e+1] // block_size)
        blocks_per_expert = padded // block_size
        n_blocks = int(blocks_per_expert.sum().item())
        if n_blocks > 0:
            owner = torch.repeat_interleave(
                torch.arange(num_experts, dtype=torch.int32), blocks_per_expert
            )
            expert_ids[lora_id, :n_blocks] = owner

        # sorted_token_ids: flat pair indices sorted (stably) by expert, laid
        # out at each expert's cumsum base.
        idx = torch.nonzero(valid, as_tuple=False).reshape(-1)
        if idx.numel() == 0:
            continue
        experts_of_idx = flat[idx]
        order = torch.argsort(experts_of_idx, stable=True)
        idx_sorted = idx[order]
        experts_sorted = experts_of_idx[order]
        # rank of each entry within its own expert group
        group_starts = torch.zeros(num_experts + 1, dtype=torch.int64)
        group_starts[1:] = torch.cumsum(counts, 0)
        within = torch.arange(idx_sorted.numel(), dtype=torch.int64) - group_starts[
            experts_sorted
        ]
        dest = cumsum[experts_sorted] + within
        sorted_token_ids[lora_id, dest] = idx_sorted.to(torch.int32)

    return sorted_token_ids, expert_ids, num_tokens_post_padded


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    w = workload
    M, K, rank = w.M, w.K, w.rank
    top_k, num_experts, max_loras = w.top_k, w.num_experts, w.max_loras
    num_slices, N_per_slice = w.num_slices, w.N_per_slice
    block_size_m = w.block_size_m

    num_sequences = max(1, min(M, 8))
    topk_ids_cpu, topk_weights_cpu = _assign_experts(M, num_experts, top_k)
    token_lora_cpu = _assign_loras(M, num_sequences, max_loras)
    lora_ids_cpu = torch.full((max_loras + 1,), -1, dtype=torch.int32)
    uniq = torch.unique(token_lora_cpu, sorted=True)
    lora_ids_cpu[: uniq.size(0)].copy_(uniq)
    adapter_enabled_cpu = torch.ones(max_loras + 1, dtype=torch.int32)

    # Sorted-path block-assignment metadata (the prefill default).
    max_pad = topk_ids_cpu.numel() + num_experts * (block_size_m - 1)
    max_pad = _round_up(max_pad, block_size_m)
    max_blocks = _ceildiv(max_pad, block_size_m)
    sorted_token_ids_cpu, expert_ids_cpu, num_post_cpu = _moe_lora_align_block_size(
        topk_ids_cpu,
        token_lora_cpu,
        lora_ids_cpu,
        adapter_enabled_cpu,
        num_experts,
        block_size_m,
        max_loras,
        max_pad,
        max_blocks,
    )

    topk_weights = topk_weights_cpu.to(device=device, dtype=DTYPE)
    token_lora_mapping = token_lora_cpu.to(device)
    lora_ids = lora_ids_cpu.to(device)
    adapter_enabled = adapter_enabled_cpu.to(device)
    sorted_token_ids = sorted_token_ids_cpu.to(device).contiguous()
    expert_ids = expert_ids_cpu.to(device).contiguous()
    num_post = num_post_cpu.to(device)

    lora_a = [
        torch.randn((max_loras, num_experts, rank, K), dtype=DTYPE, device=device)
        / max(K, 1) ** 0.5
        for _ in range(num_slices)
    ]
    lora_b = [
        torch.randn(
            (max_loras, num_experts, N_per_slice, rank), dtype=DTYPE, device=device
        )
        / max(rank, 1) ** 0.5
        for _ in range(num_slices)
    ]
    hidden = torch.randn((M, K), dtype=DTYPE, device=device)
    # Base-output template. Both implementations accumulate the LoRA delta
    # into a fresh clone of this (ADD_INPUTS semantics), so repeated calls on
    # the same inputs are idempotent.
    out_template = torch.randn(
        (M, top_k, num_slices * N_per_slice), dtype=DTYPE, device=device
    )

    # CPU tensor by API contract (torch.compile compatibility).
    num_active = torch.tensor([max_loras + 1], dtype=torch.int32, device="cpu")

    return {
        "out_template": out_template,
        "qcurr_hidden_states": hidden,
        "lora_a_stacked": lora_a,
        "lora_b_stacked": lora_b,
        "topk_weights": topk_weights,
        "sorted_token_ids": sorted_token_ids,
        "expert_ids": expert_ids,
        "num_tokens_post_padded": num_post,
        "token_lora_mapping": token_lora_mapping,
        "max_lora_rank": rank,
        "top_k_num": top_k,
        "lora_ids": lora_ids,
        "num_active_loras": num_active,
        "adapter_enabled": adapter_enabled,
        "block_size_m": block_size_m,
        "mul_routed_weight": False,
    }
