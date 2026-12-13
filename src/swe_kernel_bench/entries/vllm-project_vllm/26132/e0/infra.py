# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the fp8_ds_mla KV-cache write kernel."""

import random
from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    block_size: int
    num_blocks: int
    dtype: torch.dtype = torch.float16


# Shapes and dtype taken from the PR's own benchmark table: "Data type:
# torch.float16", tokens = 42, 128, 256, 512, 1024, 2048 with kv_lora_rank=512,
# qk_rope_head_dim=64, block_size=16 and num_blocks = tokens/4.  tokens=42 /
# num_blocks=8 is also the configuration used by
# tests/kernels/attention/test_cache.py::test_concat_and_cache_ds_mla.
FULL_WORKLOADS = [
    Workload("tokens42_r512_p64_bs16_nb8_fp16",
             num_tokens=42, kv_lora_rank=512, qk_rope_head_dim=64,
             block_size=16, num_blocks=8),
    Workload("tokens128_r512_p64_bs16_nb32_fp16",
             num_tokens=128, kv_lora_rank=512, qk_rope_head_dim=64,
             block_size=16, num_blocks=32),
    Workload("tokens256_r512_p64_bs16_nb64_fp16",
             num_tokens=256, kv_lora_rank=512, qk_rope_head_dim=64,
             block_size=16, num_blocks=64),
    Workload("tokens512_r512_p64_bs16_nb128_fp16",
             num_tokens=512, kv_lora_rank=512, qk_rope_head_dim=64,
             block_size=16, num_blocks=128),
    Workload("tokens1024_r512_p64_bs16_nb256_fp16",
             num_tokens=1024, kv_lora_rank=512, qk_rope_head_dim=64,
             block_size=16, num_blocks=256),
    Workload("tokens2048_r512_p64_bs16_nb512_fp16",
             num_tokens=2048, kv_lora_rank=512, qk_rope_head_dim=64,
             block_size=16, num_blocks=512),
    # bfloat16 coverage: the dtype the unchanged
    # tests/kernels/attention/test_cache.py::test_concat_and_cache_ds_mla
    # validates the kernel on (DTYPES = [bfloat16, float], float skipped since
    # itemsize != 2), at that test's own shapes and at the largest table shape.
    Workload("tokens42_r512_p64_bs16_nb8_bf16",
             num_tokens=42, kv_lora_rank=512, qk_rope_head_dim=64,
             block_size=16, num_blocks=8, dtype=torch.bfloat16),
    Workload("tokens2048_r512_p64_bs16_nb512_bf16",
             num_tokens=2048, kv_lora_rank=512, qk_rope_head_dim=64,
             block_size=16, num_blocks=512, dtype=torch.bfloat16),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[0],
    FULL_WORKLOADS[5],
    FULL_WORKLOADS[6],
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    num_tokens = workload.num_tokens
    kv_lora_rank = workload.kv_lora_rank
    qk_rope_head_dim = workload.qk_rope_head_dim
    dtype = workload.dtype

    total_slots = workload.num_blocks * workload.block_size
    slot_mapping_lst = random.sample(range(total_slots), num_tokens)
    slot_mapping = torch.tensor(slot_mapping_lst, dtype=torch.long,
                                device=device)

    kv_c = torch.randn(num_tokens, kv_lora_rank, dtype=dtype, device=device)
    k_pe = torch.randn(num_tokens, qk_rope_head_dim, dtype=dtype,
                       device=device)

    # fp8_ds_mla entry layout: kv_lora_rank packed 8-bit NoPE values, then
    # 4 fp32 tile scales, then qk_rope_head_dim 16-bit RoPE values.
    entry_size = kv_lora_rank + (4 * 4) + (2 * qk_rope_head_dim)
    kv_cache = torch.zeros(workload.num_blocks, workload.block_size,
                           entry_size, dtype=torch.uint8, device=device)

    scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    return {
        "kv_c": kv_c,
        "k_pe": k_pe,
        "kv_cache": kv_cache,
        "slot_mapping": slot_mapping,
        "scale": scale,
    }
