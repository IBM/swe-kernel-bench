# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_total_tokens: int   # rows available in kv_c / k_pe (full local batch)
    num_tokens: int         # rows selected by cp_local_token_select_indices
    kv_lora_rank: int
    qk_rope_head_dim: int
    block_size: int
    num_blocks: int
    dtype: torch.dtype


# All dimensions come from the MLA cache-kernel parameters in
# tests/kernels/attention/test_cache.py (test_concat_and_cache_mla, the op this
# kernel fuses into): KV_LORA_RANKS=[512], QK_ROPE_HEAD_DIMS=[64],
# BLOCK_SIZES_MLA=[16], NUM_TOKENS_MLA=[42], NUM_BLOCKS_MLA=[8],
# DTYPES=[torch.bfloat16, torch.float].  num_total_tokens is num_tokens times
# the DCP world size, since with an interleaved DCP layout each rank owns
# every dcp_world_size-th token; the PR description of the consuming feature
# PR (#23734) gives dcp_world_size in {2, 4, 8} for the multi-rank cases that
# actually need context-parallel row selection.
FULL_WORKLOADS = [
    Workload(
        "tok42_dcp2_r512_pe64_bs16_bf16",
        num_total_tokens=84,
        num_tokens=42,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=16,
        num_blocks=8,
        dtype=torch.bfloat16,
    ),
    Workload(
        "tok42_dcp2_r512_pe64_bs16_fp32",
        num_total_tokens=84,
        num_tokens=42,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=16,
        num_blocks=8,
        dtype=torch.float32,
    ),
    Workload(
        "tok42_dcp4_r512_pe64_bs16_bf16",
        num_total_tokens=168,
        num_tokens=42,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=16,
        num_blocks=8,
        dtype=torch.bfloat16,
    ),
    Workload(
        "tok42_dcp8_r512_pe64_bs16_bf16",
        num_total_tokens=336,
        num_tokens=42,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=16,
        num_blocks=8,
        dtype=torch.bfloat16,
    ),
]

QUICK_WORKLOADS = [FULL_WORKLOADS[0], FULL_WORKLOADS[1]]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    w = workload
    entry_size = w.kv_lora_rank + w.qk_rope_head_dim

    kv_c = torch.randn(w.num_total_tokens, w.kv_lora_rank,
                       dtype=w.dtype, device=device)
    k_pe = torch.randn(w.num_total_tokens, w.qk_rope_head_dim,
                       dtype=w.dtype, device=device)

    # Decode context parallelism stores the token whose index is i on the rank
    # with dcp_rank == i % dcp_world_size, so the local rank selects a strided
    # subset of the full token range (see PR #23734 description).
    stride = w.num_total_tokens // w.num_tokens
    cp_local_token_select_indices = torch.arange(
        0, w.num_tokens * stride, stride, dtype=torch.long, device=device)

    # slot_mapping holds distinct slots in the paged cache; -1 marks padding.
    total_slots = w.num_blocks * w.block_size
    slot_mapping = torch.randperm(total_slots, device=device,
                                  dtype=torch.long)[:w.num_tokens]

    kv_cache = torch.zeros(w.num_blocks, w.block_size, entry_size,
                           dtype=w.dtype, device=device)

    return {
        "kv_c": kv_c,
        "k_pe": k_pe,
        "cp_local_token_select_indices": cp_local_token_select_indices,
        "kv_cache": kv_cache,
        "slot_mapping": slot_mapping,
    }
