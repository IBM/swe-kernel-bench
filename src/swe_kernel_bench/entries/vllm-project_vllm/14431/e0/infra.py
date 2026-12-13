# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-License-Identifier: Apache-2.0
#
# Authors:
# - Burkhard Ringlein <ngl@zurich.ibm.com>
# - Jan van Lunteren <jvl@zurich.ibm.com>
# - Chih-Chieh Yang <chih.chieh.yang@ibm.com>
# - Thomas Parnell <tpa@zurich.ibm.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the paged-attention decode kernel.

Shapes and tensor construction follow the vLLM kernel test that exercises
``chunked_prefill_paged_decode`` (tests/kernels/test_prefix_prefill.py):
``num_heads=64``, ``num_queries_per_kv in (1, 8, 64)``, ``head_size in
(128, 96, 24)``, ``block_size=32``, ``cache_size=640`` blocks, batch size 10,
context lengths drawn up to 1024, fp16 tensors filled with
``uniform_(-1e-3, 1e-3)`` and a randomly permuted block table.  The sliding
window values come from that test's ``SLIDING_WINDOW`` list and the ALiBi
slopes from its ``test_contexted_kv_attention_alibi`` helper.  The
``llama31_8b`` workload uses the GQA shape of the model measured in the PR
description (32 query heads, 8 KV heads, head size 128).
"""

import math
from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_seqs: int
    num_query_heads: int
    num_kv_heads: int
    head_size: int
    block_size: int
    max_seq_len: int
    num_blocks: int
    dtype: torch.dtype = torch.float16
    sliding_window: int = 0
    use_alibi_slopes: bool = False


FULL_WORKLOADS = [
    # llama3.1-8B GQA shape (PR description): 32 query heads / 8 KV heads.
    Workload("llama31_8b_bs10_ctx1024", num_seqs=10, num_query_heads=32,
             num_kv_heads=8, head_size=128, block_size=32, max_seq_len=1024,
             num_blocks=640),
    # test_prefix_prefill parametrizations: num_heads=64, nqpkv in (1, 8, 64).
    Workload("h64_nqpkv1_hs128", num_seqs=10, num_query_heads=64,
             num_kv_heads=64, head_size=128, block_size=32, max_seq_len=1024,
             num_blocks=640),
    Workload("h64_nqpkv8_hs128", num_seqs=10, num_query_heads=64,
             num_kv_heads=8, head_size=128, block_size=32, max_seq_len=1024,
             num_blocks=640),
    Workload("h64_nqpkv64_hs128", num_seqs=10, num_query_heads=64,
             num_kv_heads=1, head_size=128, block_size=32, max_seq_len=1024,
             num_blocks=640),
    Workload("h64_nqpkv8_hs96", num_seqs=10, num_query_heads=64,
             num_kv_heads=8, head_size=96, block_size=32, max_seq_len=1024,
             num_blocks=640),
    Workload("h64_nqpkv8_hs24", num_seqs=10, num_query_heads=64,
             num_kv_heads=8, head_size=24, block_size=32, max_seq_len=1024,
             num_blocks=640),
    # SLIDING_WINDOW = [0, 16, 64, 128, 256, 512, 2048] in the kernel test.
    Workload("h64_nqpkv8_hs128_swin16", num_seqs=10, num_query_heads=64,
             num_kv_heads=8, head_size=128, block_size=32, max_seq_len=1024,
             num_blocks=640, sliding_window=16),
    Workload("h64_nqpkv8_hs128_swin256", num_seqs=10, num_query_heads=64,
             num_kv_heads=8, head_size=128, block_size=32, max_seq_len=1024,
             num_blocks=640, sliding_window=256),
    Workload("llama31_8b_bs10_ctx1024_swin512", num_seqs=10,
             num_query_heads=32, num_kv_heads=8, head_size=128, block_size=32,
             max_seq_len=1024, num_blocks=640, sliding_window=512),
    # test_contexted_kv_attention_alibi: same shapes, ALiBi slopes enabled.
    Workload("h64_nqpkv8_hs128_alibi", num_seqs=10, num_query_heads=64,
             num_kv_heads=8, head_size=128, block_size=32, max_seq_len=1024,
             num_blocks=640, use_alibi_slopes=True),
    Workload("h64_nqpkv1_hs128_alibi", num_seqs=10, num_query_heads=64,
             num_kv_heads=64, head_size=128, block_size=32, max_seq_len=1024,
             num_blocks=640, use_alibi_slopes=True),
    Workload("llama31_8b_bs10_ctx1024_alibi", num_seqs=10, num_query_heads=32,
             num_kv_heads=8, head_size=128, block_size=32, max_seq_len=1024,
             num_blocks=640, use_alibi_slopes=True),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[0],
    FULL_WORKLOADS[2],
    FULL_WORKLOADS[6],
    FULL_WORKLOADS[9],
]


def _get_alibi_slopes(total_num_heads: int, device: str) -> torch.Tensor:
    closest_power_of_2 = 2**math.floor(math.log2(total_num_heads))
    base = torch.tensor(
        2**(-(2**-(math.log2(closest_power_of_2) - 3))),
        dtype=torch.float32,
        device=device,
    )
    powers = torch.arange(1, 1 + closest_power_of_2, dtype=torch.int32,
                          device=device)
    slopes = torch.pow(base, powers)

    if closest_power_of_2 != total_num_heads:
        extra_base = torch.tensor(
            2**(-(2**-(math.log2(2 * closest_power_of_2) - 3))),
            dtype=torch.float32,
            device=device,
        )
        num_remaining_heads = min(closest_power_of_2,
                                  total_num_heads - closest_power_of_2)
        extra_powers = torch.arange(start=1,
                                    end=1 + 2 * num_remaining_heads,
                                    step=2,
                                    dtype=torch.int32,
                                    device=device)
        slopes = torch.cat([slopes, torch.pow(extra_base, extra_powers)],
                           dim=0)
    return slopes


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    w = workload
    dtype = w.dtype
    x = 16 // torch.tensor([], dtype=dtype).element_size()

    # Query: one token per sequence (decode), uniform(-1e-3, 1e-3) as in the
    # vLLM kernel test.
    query = torch.empty(w.num_seqs, w.num_query_heads, w.head_size,
                        dtype=dtype, device=device)
    query.uniform_(-1e-3, 1e-3)

    # KV cache laid out exactly as the kernel expects:
    #   key_cache   : [num_blocks, num_kv_heads, head_size // x, block_size, x]
    #   value_cache : [num_blocks, num_kv_heads, head_size, block_size]
    key_cache = torch.empty(w.num_blocks, w.block_size, w.num_kv_heads,
                            w.head_size, dtype=dtype, device=device)
    key_cache.uniform_(-1e-3, 1e-3)
    value_cache = torch.empty(w.num_blocks, w.block_size, w.num_kv_heads,
                              w.head_size, dtype=dtype, device=device)
    value_cache.uniform_(-1e-3, 1e-3)
    key_cache = (key_cache.view(w.num_blocks, w.block_size, w.num_kv_heads,
                                w.head_size // x, x).permute(0, 2, 3, 1,
                                                             4).contiguous())
    value_cache = value_cache.permute(0, 2, 3, 1).contiguous()

    max_blocks_per_seq = (w.max_seq_len + w.block_size - 1) // w.block_size
    perm = torch.randperm(w.num_blocks, device=device)
    block_table = perm[:w.num_seqs * max_blocks_per_seq].view(
        w.num_seqs, max_blocks_per_seq).to(torch.int32)

    seq_lens = torch.randint(16, w.max_seq_len + 1, (w.num_seqs, ),
                             device=device, dtype=torch.int32)

    # Decode: every sequence contributes exactly one query token.
    query_start_loc = torch.arange(w.num_seqs + 1, device=device,
                                   dtype=torch.int32)

    k_scale = torch.tensor(1.0, dtype=torch.float32, device=device)
    v_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    alibi_slopes = None
    if w.use_alibi_slopes:
        alibi_slopes = _get_alibi_slopes(w.num_query_heads, device)

    return {
        "alibi_slopes": alibi_slopes,
        "sliding_window": w.sliding_window,
        "query": query,
        "key_cache": key_cache,
        "value_cache": value_cache,
        "block_table": block_table,
        "seq_lens": seq_lens,
        "query_start_loc": query_start_loc,
        "num_kv_heads": w.num_kv_heads,
        "scale": float(1.0 / (w.head_size**0.5)),
        "k_scale": k_scale,
        "v_scale": v_scale,
    }
