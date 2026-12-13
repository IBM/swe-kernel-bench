# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for single-query cached KV attention (paged decode attention)."""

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
    max_context_len: int
    dtype: torch.dtype


# Shapes follow tests/kernels/attention.py in the PR:
# num_tokens=37, num_heads=3, head_size in {64, 80, 96, 128, 256},
# block_size in {8, 16}, num_blocks=1024, context lengths drawn from [1, 4096],
# dtypes half and float.
FULL_WORKLOADS = [
    Workload("t37_h3_d64_b16_half", 37, 3, 64, 16, 1024, 4096, torch.half),
    Workload("t37_h3_d80_b16_half", 37, 3, 80, 16, 1024, 4096, torch.half),
    Workload("t37_h3_d96_b8_half", 37, 3, 96, 8, 1024, 4096, torch.half),
    Workload("t37_h3_d128_b16_half", 37, 3, 128, 16, 1024, 4096, torch.half),
    Workload("t37_h3_d256_b16_half", 37, 3, 256, 16, 1024, 4096, torch.half),
    Workload("t37_h3_d128_b16_float", 37, 3, 128, 16, 1024, 4096, torch.float),
    Workload("t37_h3_d64_b8_float", 37, 3, 64, 8, 1024, 4096, torch.float),
]

QUICK_WORKLOADS = [
    Workload("t37_h3_d64_b16_half", 37, 3, 64, 16, 1024, 4096, torch.half),
    Workload("t37_h3_d128_b16_half", 37, 3, 128, 16, 1024, 4096, torch.half),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    num_tokens = workload.num_tokens
    num_heads = workload.num_heads
    head_size = workload.head_size
    block_size = workload.block_size
    num_blocks = workload.num_blocks
    dtype = workload.dtype

    query = torch.randn(
        num_tokens, num_heads, head_size, dtype=dtype, device=device)
    x = 16 // torch.tensor([], dtype=dtype).element_size()
    key_block_shape = (num_heads, head_size // x, block_size, x)
    key_cache = torch.randn(
        size=(num_blocks, *key_block_shape), dtype=dtype, device=device)
    value_block_shape = (num_heads, head_size, block_size)
    value_cache = torch.randn(
        size=(num_blocks, *value_block_shape), dtype=dtype, device=device)

    context_lens = [
        random.randint(1, workload.max_context_len) for _ in range(num_tokens)
    ]
    # Keep the padded logits buffer sized by the workload's stated maximum so
    # the shared-memory budget does not depend on the random draw.
    context_lens[0] = workload.max_context_len
    max_context_len = max(context_lens)
    context_lens = torch.tensor(context_lens, dtype=torch.int, device=device)

    max_num_blocks_per_seq = (max_context_len + block_size - 1) // block_size
    block_tables = []
    for _ in range(num_tokens):
        block_table = [
            random.randint(0, num_blocks - 1)
            for _ in range(max_num_blocks_per_seq)
        ]
        block_tables.append(block_table)
    block_tables = torch.tensor(block_tables, dtype=torch.int, device=device)

    scale = float(1.0 / (head_size ** 0.5))

    return {
        "query": query,
        "key_cache": key_cache,
        "value_cache": value_cache,
        "block_tables": block_tables,
        "context_lens": context_lens,
        "scale": scale,
        "block_size": block_size,
        "max_context_len": max_context_len,
    }
