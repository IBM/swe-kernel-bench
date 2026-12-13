# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Gather fp8_ds_mla KV-cache tokens into a contiguous bf16 workspace."""

import torch

KV_LORA_RANK = 512
ROPE_DIM = 64


def source_impl(
    *,
    src_cache: torch.Tensor,  # [num_blocks, block_size, 656] uint8
    dst: torch.Tensor,  # [tot_tokens, 576] bfloat16
    block_table: torch.Tensor,  # [batch, max_blocks] int32
    seq_lens: torch.Tensor,  # [batch] int32
    workspace_starts: torch.Tensor,  # [batch] int32
    batch_size: int,
) -> torch.Tensor:
    num_blocks, block_size, entry_size = src_cache.shape
    flat_cache = src_cache.view(num_blocks * block_size, entry_size)

    for b in range(batch_size):
        seq_len = int(seq_lens[b])
        if seq_len == 0:
            continue
        start = int(workspace_starts[b])

        pos = torch.arange(seq_len, device=src_cache.device)
        block_ids = block_table[b].long()[pos // block_size]
        slots = block_ids * block_size + (pos % block_size)
        entries = flat_cache[slots]  # [seq_len, 656]

        # First 512 bytes: fp8_e4m3 "no-PE" values, one fp32 scale per 128-element tile
        # stored in the following 16 bytes.
        no_pe = entries[:, :KV_LORA_RANK].view(torch.float8_e4m3fn)
        scales = entries[:, KV_LORA_RANK : KV_LORA_RANK + 16].view(torch.float32)
        deq = no_pe.to(torch.float32).view(seq_len, 4, 128) * scales.unsqueeze(-1)

        # Last 128 bytes: 64 unquantized bf16 RoPE values.
        rope = entries[:, KV_LORA_RANK + 16 :].view(torch.bfloat16)

        dst[start : start + seq_len, :KV_LORA_RANK] = deq.view(
            seq_len, KV_LORA_RANK
        ).to(torch.bfloat16)
        dst[start : start + seq_len, KV_LORA_RANK:] = rope

    return dst
