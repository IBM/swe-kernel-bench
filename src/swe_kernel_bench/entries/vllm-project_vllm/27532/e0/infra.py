# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the fp8_ds_mla KV-cache gather + up-convert kernel."""

from dataclasses import dataclass, field

import torch

KV_LORA_RANK = 512  # number of fp8 "no-PE" values per token
ROPE_DIM = 64  # number of bf16 RoPE values per token
HEAD_DIM = KV_LORA_RANK + ROPE_DIM  # 576
# fp8_ds_mla entry: 512 bytes fp8 + 4 fp32 scales (16 bytes) + 64 bf16 rope (128 bytes)
ENTRY_SIZE = KV_LORA_RANK + 4 * 4 + 2 * ROPE_DIM  # 656
BLOCK_SIZE = 64  # FlashMLASparseBackend.get_supported_kernel_block_sizes()


@dataclass
class Workload:
    name: str
    seq_lens: list[int] = field(default_factory=list)
    block_size: int = BLOCK_SIZE


# The launcher is only ever called per prefill chunk: decode requests (query_len
# <= 1) are handled by the fp8 decode kernel and never reach this gather, so each
# workload's seq_lens are the *prefill* subset of a sparse-MLA batch spec.
FULL_WORKLOADS = [
    # sparse-MLA backend test batch specs (all-prefill batches)
    Workload("small_prefill_b2", seq_lens=[32, 40]),
    Workload("single_prefill_b1", seq_lens=[1024]),
    Workload("large_q_prefill_b2", seq_lens=[1024, 1024]),
    Workload("medium_prefill_b4", seq_lens=[256, 512, 1024, 2048]),
    # mixed_medium: query_lens=[1,1,1,7,7,7] -> decodes first, so the prefill
    # chunk passed to this kernel is the trailing three requests.
    Workload("mixed_medium_prefill_b3", seq_lens=[512, 1024, 2048]),
    # large_prefill batch spec: seq_lens=[4096]*8 (fits one chunk of the
    # 5*max_model_len-token workspace)
    Workload("large_prefill_b8", seq_lens=[4096] * 8),
]

QUICK_WORKLOADS = [
    Workload("small_prefill_b2", seq_lens=[32, 40]),
    Workload("medium_prefill_b4", seq_lens=[256, 512, 1024, 2048]),
]


def _quantize_fp8_ds_mla(
    kv_c: torch.Tensor, k_pe: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack kv_c/k_pe the way concat_and_cache_mla(kv_cache_dtype="fp8_ds_mla") does.

    The no-PE part is quantized to fp8-e4m3 with one dynamic fp32 scale per
    128-element tile (scale = max|x| / 448, floored at FLT_MIN); the RoPE part is
    stored as bf16 verbatim.
    """
    num_tokens = kv_c.shape[0]
    tiles = kv_c.float().view(num_tokens, 4, 128)
    scales = tiles.abs().amax(dim=-1) / 448.0
    scales = torch.clamp(scales, min=torch.finfo(torch.float32).tiny)
    quant = (tiles / scales.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return (
        quant.view(num_tokens, KV_LORA_RANK),
        scales,
        k_pe.to(torch.bfloat16).view(num_tokens, ROPE_DIM),
    )


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    seq_lens_list = list(workload.seq_lens)
    block_size = workload.block_size
    batch_size = len(seq_lens_list)
    tot_tokens = sum(seq_lens_list)

    max_blocks_per_req = (max(seq_lens_list) + block_size - 1) // block_size
    num_blocks = max(2048, (tot_tokens + block_size - 1) // block_size + 1)

    # Latent + rope values follow the sparse-MLA test harness: torch.rand in bf16.
    kv_c = torch.rand(tot_tokens, KV_LORA_RANK, dtype=torch.bfloat16, device=device)
    k_pe = torch.rand(tot_tokens, ROPE_DIM, dtype=torch.bfloat16, device=device)
    quant, scales, rope = _quantize_fp8_ds_mla(kv_c, k_pe)

    src_cache = torch.zeros(
        num_blocks, block_size, ENTRY_SIZE, dtype=torch.uint8, device=device
    )

    # Scatter the tokens into randomly permuted physical blocks, request by request.
    perm = torch.randperm(num_blocks, device=device)[: batch_size * max_blocks_per_req]
    block_table = torch.full(
        (batch_size, max_blocks_per_req), 0, dtype=torch.int32, device=device
    )
    block_table.copy_(perm.view(batch_size, max_blocks_per_req).to(torch.int32))

    flat = src_cache.view(num_blocks * block_size, ENTRY_SIZE)
    tok = 0
    for b, s_len in enumerate(seq_lens_list):
        pos = torch.arange(s_len, device=device)
        blk = block_table[b].long()[pos // block_size]
        slots = blk * block_size + (pos % block_size)
        rows = flat[slots]
        rows[:, :KV_LORA_RANK] = quant[tok : tok + s_len].view(torch.uint8)
        rows[:, KV_LORA_RANK : KV_LORA_RANK + 16] = scales[tok : tok + s_len].view(
            torch.uint8
        )
        rows[:, KV_LORA_RANK + 16 :] = rope[tok : tok + s_len].view(torch.uint8)
        flat[slots] = rows
        tok += s_len

    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)
    workspace_starts = torch.zeros(batch_size, dtype=torch.int32, device=device)
    workspace_starts[1:] = torch.cumsum(seq_lens[:-1], dim=0)

    dst = torch.zeros(tot_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device)

    return {
        "src_cache": src_cache,
        "dst": dst,
        "block_table": block_table,
        "seq_lens": seq_lens,
        "workspace_starts": workspace_starts,
        "batch_size": batch_size,
    }
