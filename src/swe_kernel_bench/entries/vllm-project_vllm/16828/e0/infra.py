# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

# Workload definitions and input construction for the unified paged-attention
# benchmark.
#
# Shapes/dtypes follow tests/kernels/test_triton_unified_attention.py from the
# PR: the two `seq_lens` parametrizations, NUM_HEADS [(4, 4), (8, 2), (16, 2)],
# HEAD_SIZES [128, 256], BLOCK_SIZES [16, 32], DTYPES [float16, bfloat16],
# sliding_window [None, 256] and NUM_BLOCKS [2048, 32768].

from dataclasses import dataclass, field

import torch


@dataclass
class Workload:
    name: str
    # list of (query_len, kv_len) pairs, one per sequence
    seq_lens: list = field(default_factory=list)
    num_query_heads: int = 4
    num_kv_heads: int = 4
    head_size: int = 128
    block_size: int = 16
    num_blocks: int = 2048
    sliding_window: int = 0          # 0 disables
    soft_cap: float = 0.0            # 0 disables
    dtype: str = "float16"


_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


# The test file's own two seq_lens parametrizations: a mixed
# prefill/chunked-prefill/decode batch, and a pure decode batch.
_MIXED = [(1, 1328), (5, 18), (129, 463)]
_DECODE = [(1, 523), (1, 37), (1, 2011)]


FULL_WORKLOADS = [
    # ---- the PR's unit-test configurations -------------------------------
    Workload("mixed_h4_4_d128_bs16_fp16",
             seq_lens=_MIXED, num_query_heads=4, num_kv_heads=4,
             head_size=128, block_size=16, num_blocks=2048, dtype="float16"),
    Workload("mixed_h8_2_d128_bs16_fp16",
             seq_lens=_MIXED, num_query_heads=8, num_kv_heads=2,
             head_size=128, block_size=16, num_blocks=2048, dtype="float16"),
    Workload("mixed_h16_2_d128_bs32_bf16",
             seq_lens=_MIXED, num_query_heads=16, num_kv_heads=2,
             head_size=128, block_size=32, num_blocks=2048, dtype="bfloat16"),
    Workload("mixed_h8_2_d256_bs16_fp16",
             seq_lens=_MIXED, num_query_heads=8, num_kv_heads=2,
             head_size=256, block_size=16, num_blocks=2048, dtype="float16"),
    Workload("mixed_h8_2_d128_bs16_swa256_fp16",
             seq_lens=_MIXED, num_query_heads=8, num_kv_heads=2,
             head_size=128, block_size=16, num_blocks=2048,
             sliding_window=256, dtype="float16"),
    Workload("decode_h16_2_d128_bs16_fp16",
             seq_lens=_DECODE, num_query_heads=16, num_kv_heads=2,
             head_size=128, block_size=16, num_blocks=2048, dtype="float16"),
    Workload("decode_h8_2_d128_bs32_bf16",
             seq_lens=_DECODE, num_query_heads=8, num_kv_heads=2,
             head_size=128, block_size=32, num_blocks=2048, dtype="bfloat16"),
    Workload("decode_h16_2_d256_bs32_bf16",
             seq_lens=_DECODE, num_query_heads=16, num_kv_heads=2,
             head_size=256, block_size=32, num_blocks=2048, dtype="bfloat16"),
    Workload("decode_h8_2_d128_bs16_swa256_fp16",
             seq_lens=_DECODE, num_query_heads=8, num_kv_heads=2,
             head_size=128, block_size=16, num_blocks=2048,
             sliding_window=256, dtype="float16"),
    # NUM_BLOCKS also includes 32768 in the test file ("one value large enough
    # to test overflow in index calculation").
    Workload("mixed_h16_2_d128_bs16_nb32768_fp16",
             seq_lens=_MIXED, num_query_heads=16, num_kv_heads=2,
             head_size=128, block_size=16, num_blocks=32768,
             dtype="float16"),
    Workload("decode_h4_4_d128_bs16_nb32768_bf16",
             seq_lens=_DECODE, num_query_heads=4, num_kv_heads=4,
             head_size=128, block_size=16, num_blocks=32768,
             dtype="bfloat16"),
]


QUICK_WORKLOADS = [
    FULL_WORKLOADS[0],   # mixed_h4_4_d128_bs16_fp16
    FULL_WORKLOADS[1],   # mixed_h8_2_d128_bs16_fp16
    FULL_WORKLOADS[5],   # decode_h16_2_d128_bs16_fp16
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = _DTYPES[workload.dtype]

    query_lens = [x[0] for x in workload.seq_lens]
    kv_lens = [x[1] for x in workload.seq_lens]
    num_seqs = len(workload.seq_lens)
    num_query_heads = workload.num_query_heads
    num_kv_heads = workload.num_kv_heads
    head_size = workload.head_size
    block_size = workload.block_size
    num_blocks = workload.num_blocks

    assert num_query_heads % num_kv_heads == 0
    for q_len, kv_len in workload.seq_lens:
        assert q_len <= kv_len

    max_kv_len = max(kv_lens)
    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    # Cap so that the block tables of all sequences can be disjoint.
    assert num_seqs * max_num_blocks_per_seq <= num_blocks

    # Same construction as the PR's unit test: N(0, 1) query and KV cache.
    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype,
                        device=device)
    # flash layout: [num_blocks, block_size, num_kv_heads, head_size]
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype,
                            device=device)
    value_cache = torch.randn_like(key_cache)

    cu_seqlens_q = torch.tensor([0] + query_lens, dtype=torch.int32,
                                device=device).cumsum(dim=0,
                                                      dtype=torch.int32)
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)

    # Give every sequence its own disjoint set of physical blocks so that the
    # two KV-cache layouts below describe exactly the same logical KV values.
    perm = torch.randperm(num_blocks, device=device)[:num_seqs *
                                                     max_num_blocks_per_seq]
    block_tables = perm.to(torch.int32).reshape(num_seqs,
                                                max_num_blocks_per_seq)

    # ---- the pre-PR backend's view of the same data ----------------------
    # The pre-PR Triton path is fed (a) the new tokens' key/value tensors and
    # (b) a paged cache holding only the *context* (everything before the new
    # tokens), in the vLLM PagedAttention layout:
    #   key_cache   [num_blocks, num_kv_heads, head_size // x, block_size, x]
    #   value_cache [num_blocks, num_kv_heads, head_size, block_size]
    # Build both here, outside the timed region, from the flash-layout cache.
    x = 16 // key_cache.element_size()

    # [num_blocks, num_kv_heads, head_size, block_size]
    value_paged = value_cache.permute(0, 2, 3, 1).contiguous()
    # [num_blocks, num_kv_heads, head_size // x, block_size, x]
    key_paged = key_cache.reshape(num_blocks, block_size, num_kv_heads,
                                  head_size // x,
                                  x).permute(0, 2, 3, 1, 4).contiguous()

    # New-token key/value, gathered from the cache rows the queries occupy.
    key = torch.empty(sum(query_lens),
                      num_kv_heads,
                      head_size,
                      dtype=dtype,
                      device=device)
    value = torch.empty_like(key)
    start = 0
    for i in range(num_seqs):
        q_len = query_lens[i]
        kv_len = kv_lens[i]
        ctx_len = kv_len - q_len
        flat_k = key_cache[block_tables[i].long()].reshape(
            -1, num_kv_heads, head_size)
        flat_v = value_cache[block_tables[i].long()].reshape(
            -1, num_kv_heads, head_size)
        key[start:start + q_len] = flat_k[ctx_len:kv_len]
        value[start:start + q_len] = flat_v[ctx_len:kv_len]
        start += q_len

    # Both backends are handed a preallocated output buffer and the layer's
    # existing k/v scales by their caller, so those live outside the timed
    # region. The two implementations get one buffer each, of identical shape
    # and dtype: they must not share one, because each returns the buffer it
    # wrote and the driver compares the two returned tensors -- a single shared
    # buffer would make the second call overwrite the first's result and the
    # comparison would trivially be a tensor against itself.
    output_source = torch.empty_like(query)
    output_target = torch.empty_like(query)
    k_scale = torch.ones(1, dtype=torch.float32, device=device)
    v_scale = torch.ones(1, dtype=torch.float32, device=device)

    return {
        "query": query,
        "output_source": output_source,
        "output_target": output_target,
        "k_scale": k_scale,
        "v_scale": v_scale,
        "key": key,
        "value": value,
        "key_cache": key_cache,
        "value_cache": value_cache,
        "key_cache_paged": key_paged,
        "value_cache_paged": value_paged,
        "block_tables": block_tables,
        "cu_seqlens_q": cu_seqlens_q,
        "seqused_k": seqused_k,
        "max_seqlen_q": max(query_lens),
        "max_seqlen_k": max_kv_len,
        "softmax_scale": head_size**-0.5,
        "sliding_window": workload.sliding_window,
        "soft_cap": workload.soft_cap,
    }
