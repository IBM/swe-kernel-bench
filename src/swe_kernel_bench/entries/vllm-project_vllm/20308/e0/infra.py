# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the unified Triton attention (2D / prefill) kernel."""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class Workload:
    name: str
    # (query_len, kv_len) per sequence in the batch
    seq_lens: list
    num_query_heads: int
    num_kv_heads: int
    head_size: int
    block_size: int
    num_blocks: int
    dtype: torch.dtype
    sliding_window: Optional[int] = None
    soft_cap: Optional[float] = None


# Llama-3.1-8B-Instruct attention geometry (32 query heads, 8 KV heads,
# head_size 128), the model used for the PR's benchmark_latency.py runs with
# --batch-size 1 and --input-len in {500, 1000, 1500, 2000, 4000, 8000, 16000}.
_LLAMA_8B = dict(num_query_heads=32,
                 num_kv_heads=8,
                 head_size=128,
                 block_size=16,
                 num_blocks=2048,
                 dtype=torch.bfloat16)

FULL_WORKLOADS = [
    Workload("llama8b_prefill_len500_bs1", seq_lens=[(500, 500)], **_LLAMA_8B),
    Workload("llama8b_prefill_len1000_bs1",
             seq_lens=[(1000, 1000)],
             **_LLAMA_8B),
    Workload("llama8b_prefill_len2000_bs1",
             seq_lens=[(2000, 2000)],
             **_LLAMA_8B),
    Workload("llama8b_prefill_len4000_bs1",
             seq_lens=[(4000, 4000)],
             **_LLAMA_8B),
    Workload("llama8b_prefill_len8000_bs1",
             seq_lens=[(8000, 8000)],
             **_LLAMA_8B),
    Workload("llama8b_prefill_len16000_bs1",
             seq_lens=[(16000, 16000)],
             **_LLAMA_8B),
    # Mixed prefill/decode batches taken from the kernel's own test file
    # (tests/kernels/attention/test_triton_unified_attention.py).
    Workload("mixed_q1_1328_q5_18_q129_463_h4-4_d128_b16",
             seq_lens=[(1, 1328), (5, 18), (129, 463)],
             num_query_heads=4,
             num_kv_heads=4,
             head_size=128,
             block_size=16,
             num_blocks=2048,
             dtype=torch.float16),
    Workload("mixed_q1_1328_q5_18_q129_463_h16-2_d256_b32",
             seq_lens=[(1, 1328), (5, 18), (129, 463)],
             num_query_heads=16,
             num_kv_heads=2,
             head_size=256,
             block_size=32,
             num_blocks=2048,
             dtype=torch.bfloat16),
    Workload("mixed_swindow256_h8-2_d128_b16",
             seq_lens=[(1, 1328), (5, 18), (129, 463)],
             num_query_heads=8,
             num_kv_heads=2,
             head_size=128,
             block_size=16,
             num_blocks=2048,
             dtype=torch.float16,
             sliding_window=256),
    Workload("mixed_softcap50_h8-2_d128_b16",
             seq_lens=[(1, 1328), (5, 18), (129, 463)],
             num_query_heads=8,
             num_kv_heads=2,
             head_size=128,
             block_size=16,
             num_blocks=2048,
             dtype=torch.float16,
             soft_cap=50.0),
]

QUICK_WORKLOADS = [
    Workload("llama8b_prefill_len2000_bs1",
             seq_lens=[(2000, 2000)],
             **_LLAMA_8B),
    Workload("mixed_q1_1328_q5_18_q129_463_h4-4_d128_b16",
             seq_lens=[(1, 1328), (5, 18), (129, 463)],
             num_query_heads=4,
             num_kv_heads=4,
             head_size=128,
             block_size=16,
             num_blocks=2048,
             dtype=torch.float16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    query_lens = [x[0] for x in workload.seq_lens]
    kv_lens = [x[1] for x in workload.seq_lens]
    num_seqs = len(workload.seq_lens)
    max_kv_len = max(kv_lens)

    query = torch.randn(sum(query_lens),
                        workload.num_query_heads,
                        workload.head_size,
                        dtype=workload.dtype,
                        device=device)
    key_cache = torch.randn(workload.num_blocks,
                            workload.block_size,
                            workload.num_kv_heads,
                            workload.head_size,
                            dtype=workload.dtype,
                            device=device)
    value_cache = torch.randn_like(key_cache)

    cu_seqlens_q = torch.tensor([0] + query_lens,
                                dtype=torch.int32,
                                device=device).cumsum(dim=0,
                                                      dtype=torch.int32)
    seq_lens_t = torch.tensor(kv_lens, dtype=torch.int32, device=device)

    max_num_blocks_per_seq = ((max_kv_len + workload.block_size - 1) //
                              workload.block_size)
    block_table = torch.randint(0,
                                workload.num_blocks,
                                (num_seqs, max_num_blocks_per_seq),
                                dtype=torch.int32,
                                device=device)

    return {
        "query": query,
        "key_cache": key_cache,
        "value_cache": value_cache,
        "cu_seqlens_q": cu_seqlens_q,
        "seq_lens": seq_lens_t,
        "max_seqlen_q": max(query_lens),
        "softmax_scale": workload.head_size**-0.5,
        "block_table": block_table,
        "softcap": workload.soft_cap if workload.soft_cap is not None else 0.0,
        "sliding_window": workload.sliding_window,
    }
