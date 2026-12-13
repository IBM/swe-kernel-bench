# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# End upstream legal notices.

"""Workloads for the DeepSeek-V3.2 indexer K-cache scatter."""

from dataclasses import dataclass
from typing import List

import torch


@dataclass
class Workload:
    name: str
    # Tokens scattered by this call, one entry per request (metadata.seq_lens).
    seq_lens: List[int]
    # Tokens already in the cache for each request (metadata.num_cached_tokens);
    # non-zero only for the generation-phase call.
    num_cached_tokens: List[int] = None
    head_dim: int = 128
    tokens_per_block: int = 64
    max_seq_len: int = 512
    num_layers: int = 1
    layer_idx: int = 0

    @property
    def num_tokens(self) -> int:
        return sum(self.seq_lens)

    @property
    def batch_size(self) -> int:
        return len(self.seq_lens)


# Every row is a scatter call performed by a test the PR touches; head_dim=128
# and tokens_per_block(block_size)=64 are shared by all of them.
#
#  * ctx96_bs3      - test_indexer_k_cache_scatter_custom_op: batch_size=3,
#                     tokens_per_req=[32,32,32] (num_tokens=96), max_seq_len=512,
#                     num_layers=3 and a non-layer-0 slice, i.e. the direct
#                     CUDA-vs-Python comparison this PR adds.
#  * ctx250_bs2     - test_fp8_k_cache_roundtrip: batch_size=2,
#                     num_tokens_per_req=[150,100], max_seq_len=512, num_layers=1;
#                     its indexer._update_k_cache call is the scatter.
#  * ctx8192_bs4    - test_indexer_decode_with_paged_kv_cache(batch_size=4,
#                     next_n=1) phase 1: per-sequence context lengths drawn around
#                     avg_context_len=2048 (0.7x-1.4x), max_model_len=4096,
#                     num_layers=1. Lengths are pinned to the average so the
#                     workload is deterministic.
#  * gen4_bs4       - the same test's phase 2: next_n=1 generation token per
#                     sequence appended after those context lengths.
#  * gen4_bs2_nextn2- test_indexer_decode_with_paged_kv_cache(batch_size=2,
#                     next_n=2) phase 2: 2 generation tokens per sequence.
FULL_WORKLOADS = [
    Workload("ctx96_bs3",
             seq_lens=[32, 32, 32],
             max_seq_len=512,
             num_layers=3,
             layer_idx=1),
    Workload("ctx250_bs2", seq_lens=[150, 100], max_seq_len=512),
    Workload("ctx8192_bs4", seq_lens=[2048] * 4, max_seq_len=4096),
    Workload("gen4_bs4",
             seq_lens=[1] * 4,
             num_cached_tokens=[2048] * 4,
             max_seq_len=4096),
    Workload("gen4_bs2_nextn2",
             seq_lens=[2, 2],
             num_cached_tokens=[2048, 2048],
             max_seq_len=4096),
]

QUICK_WORKLOADS = [
    Workload("ctx96_bs3",
             seq_lens=[32, 32, 32],
             max_seq_len=512,
             num_layers=3,
             layer_idx=1),
    Workload("ctx8192_bs4", seq_lens=[2048] * 4, max_seq_len=4096),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    head_dim = workload.head_dim
    quant_block_size = 128
    scale_size = head_dim // quant_block_size * 4  # float32 = 4 bytes
    per_token_size = head_dim + scale_size
    tokens_per_block = workload.tokens_per_block
    num_tokens = workload.num_tokens
    batch_size = workload.batch_size

    seq_lens = list(workload.seq_lens)
    num_cached_tokens = (list(workload.num_cached_tokens)
                         if workload.num_cached_tokens is not None else
                         [0] * batch_size)

    # Paged block table: DSACacheManager sizes the primary pool from
    # kv_cache_config.max_tokens = max_seq_len * batch_size; each request is
    # allocated enough blocks for all of its tokens (cached + new).
    final_lens = [num_cached_tokens[i] + seq_lens[i] for i in range(batch_size)]
    blocks_per_seq = (max(final_lens) + tokens_per_block -
                      1) // tokens_per_block
    max_blocks = max(
        1, (workload.max_seq_len * batch_size) // tokens_per_block)
    num_blocks = max(batch_size * blocks_per_seq, max_blocks)

    # Block ids handed out sequentially by the block manager, one contiguous run
    # of blocks per request.
    block_offsets = torch.arange(
        batch_size * blocks_per_seq, dtype=torch.int64).view(
            batch_size, blocks_per_seq)

    # Indexer.prepare's flat byte index arithmetic over the non-interleaved
    # per-block layout [fp8_tok0 .. fp8_tokN | scale_tok0 .. scale_tokN].
    block_stride = tokens_per_block * per_token_size
    scale_base_offset = tokens_per_block * head_dim

    slot_mapping_fp8 = torch.empty(num_tokens, dtype=torch.int64)
    slot_mapping_scale = torch.empty(num_tokens, dtype=torch.int64)
    token_idx = 0
    for req_idx in range(batch_size):
        for local_token_idx in range(seq_lens[req_idx]):
            global_pos = num_cached_tokens[req_idx] + local_token_idx
            block_idx_in_seq = global_pos // tokens_per_block
            pos_in_block = global_pos % tokens_per_block
            block_id = int(block_offsets[req_idx, block_idx_in_seq])
            slot_mapping_fp8[token_idx] = (
                block_id * block_stride + pos_in_block * head_dim)
            slot_mapping_scale[token_idx] = (
                block_id * block_stride + scale_base_offset
                + pos_in_block * scale_size)
            token_idx += 1

    # The K-cache pool is [num_blocks, num_indexer_layers, block_bytes]; one
    # layer's view is a non-contiguous slice of it, reshaped to
    # [num_blocks, block_size, 1, per_token_size].
    pool = torch.zeros(
        num_blocks, workload.num_layers, block_stride,
        dtype=torch.uint8, device=device)
    k_cache = pool[:, workload.layer_idx].view(
        num_blocks, tokens_per_block, 1, per_token_size)

    # FP8 K values and their per-128-element float32 scales, viewed as raw bytes
    # exactly as _update_k_cache does.
    k_fp8 = torch.randn(
        num_tokens, head_dim, device=device,
        dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    k_scale = torch.rand(
        num_tokens, head_dim // quant_block_size,
        device=device, dtype=torch.float32) + 0.5

    k_fp8_bytes = k_fp8.view(-1).view(torch.uint8).view(num_tokens, head_dim)
    k_scale_flat = k_scale.view(-1)
    if k_scale_flat.stride(-1) != 1:
        k_scale_flat = torch.as_strided(
            k_scale_flat.contiguous(), size=(k_scale_flat.numel(),),
            stride=(1,))
    k_scale_bytes = k_scale_flat.view(torch.uint8).view(
        num_tokens, scale_size)

    return {
        "k_fp8_bytes": k_fp8_bytes,
        "k_scale_bytes": k_scale_bytes,
        "k_cache": k_cache,
        "slot_mapping_fp8": slot_mapping_fp8.to(device),
        "slot_mapping_scale": slot_mapping_scale.to(device),
    }
