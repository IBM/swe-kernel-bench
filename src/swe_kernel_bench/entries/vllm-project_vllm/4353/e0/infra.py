# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for paged NHD-layout KV-cache scatter."""

import random
from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    num_heads: int
    head_size: int
    block_size: int
    num_blocks: int
    dtype: torch.dtype


# Shapes taken from tests/kernels/test_cache.py::test_reshape_and_cache_flash
# (NUM_TOKENS=[42], NUM_HEADS=[8], HEAD_SIZES=[64, 80, 96, 112, 128, 256],
#  BLOCK_SIZES=[8, 16, 32], NUM_BLOCKS=[1024, 10000], DTYPES=[half, bfloat16, float]).
FULL_WORKLOADS = [
    Workload("t42_h8_d64_bs8_nb1024_fp16", 42, 8, 64, 8, 1024, torch.half),
    Workload("t42_h8_d80_bs16_nb1024_fp16", 42, 8, 80, 16, 1024, torch.half),
    Workload("t42_h8_d112_bs16_nb1024_bf16", 42, 8, 112, 16, 1024, torch.bfloat16),
    Workload("t42_h8_d128_bs16_nb1024_fp16", 42, 8, 128, 16, 1024, torch.half),
    Workload("t42_h8_d128_bs32_nb10000_bf16", 42, 8, 128, 32, 10000, torch.bfloat16),
    Workload("t42_h8_d256_bs32_nb1024_fp32", 42, 8, 256, 32, 1024, torch.float),
    Workload("t42_h8_d96_bs8_nb10000_fp32", 42, 8, 96, 8, 10000, torch.float),
]

QUICK_WORKLOADS = [
    Workload("t42_h8_d128_bs16_nb1024_fp16", 42, 8, 128, 16, 1024, torch.half),
    Workload("t42_h8_d80_bs16_nb1024_fp16", 42, 8, 80, 16, 1024, torch.half),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    num_tokens = workload.num_tokens
    num_heads = workload.num_heads
    head_size = workload.head_size
    block_size = workload.block_size
    num_blocks = workload.num_blocks
    dtype = workload.dtype

    # Random slot mapping over distinct slots (test_reshape_and_cache_flash).
    num_slots = block_size * num_blocks
    slot_mapping_list = random.sample(range(num_slots), num_tokens)
    slot_mapping = torch.tensor(slot_mapping_list, dtype=torch.long, device=device)

    qkv = torch.randn(num_tokens, 3, num_heads, head_size, dtype=dtype, device=device)
    _, key, value = qkv.unbind(dim=1)

    # KV caches as built by create_kv_caches_with_random_flash: one
    # [num_blocks, 2, block_size, num_heads, head_size] buffer whose two halves
    # are the key and value caches, so each cache is a non-contiguous view with
    # block stride 2 * block_size * num_heads * head_size.
    scale = head_size**-0.5
    key_value_cache = torch.empty(
        size=(num_blocks, 2, block_size, num_heads, head_size),
        dtype=dtype,
        device=device,
    )
    key_value_cache.uniform_(-scale, scale)
    k_cache = key_value_cache[:, 0]
    v_cache = key_value_cache[:, 1]

    return {
        "key": key,
        "value": value,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "slot_mapping": slot_mapping,
    }
