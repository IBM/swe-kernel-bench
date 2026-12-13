# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Workloads for the Helix post-process (CP output merge) for MLA.

Shapes and input construction follow
tests/unittest/_torch/thop/parallel/test_helix_postprocess.py:

  test_helix_postprocess_basic       (cp_size, num_tokens, num_heads, kv_lora_rank)
                                     (4, 8, 2, 64), (8, 16, 4, 128), (16, 32, 8, 256)
                                     for both float16 and bfloat16
  test_helix_postprocess_edge_cases  (4, 8, 1, 16), (4, 8, 2, 2048)
                                     (its (1, 1, 1, 16), (256, 1, 1, 16) and
                                     (128, 1, 1, 16) cases launch a single
                                     (token, head) block each and are not used as
                                     timed workloads)
  test_helix_postprocess_large_inputs (16, 16, 64, 512) for float16 and bfloat16

`gathered_o` is drawn with `.uniform_(-1, 1)` and `gathered_stats` is derived from it
exactly as the test does: [..., 0] is the per-(cp, token, head) row max over
kv_lora_rank and [..., 1] is sum(exp(row - row_max)), i.e. legal softmax
max/sum-of-exp partial statistics (sum >= 1, finite max).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    cp_size: int
    num_tokens: int
    num_heads: int
    kv_lora_rank: int
    dtype: str


FULL_WORKLOADS = [
    # test_helix_postprocess_basic
    Workload("cp4_t8_h2_r64_fp16", cp_size=4, num_tokens=8, num_heads=2, kv_lora_rank=64, dtype="float16"),
    Workload("cp8_t16_h4_r128_fp16", cp_size=8, num_tokens=16, num_heads=4, kv_lora_rank=128, dtype="float16"),
    Workload("cp16_t32_h8_r256_fp16", cp_size=16, num_tokens=32, num_heads=8, kv_lora_rank=256, dtype="float16"),
    Workload("cp4_t8_h2_r64_bf16", cp_size=4, num_tokens=8, num_heads=2, kv_lora_rank=64, dtype="bfloat16"),
    Workload("cp8_t16_h4_r128_bf16", cp_size=8, num_tokens=16, num_heads=4, kv_lora_rank=128, dtype="bfloat16"),
    Workload("cp16_t32_h8_r256_bf16", cp_size=16, num_tokens=32, num_heads=8, kv_lora_rank=256, dtype="bfloat16"),
    # test_helix_postprocess_edge_cases (only the multi-block shapes)
    Workload("cp4_t8_h1_r16_fp16", cp_size=4, num_tokens=8, num_heads=1, kv_lora_rank=16, dtype="float16"),
    Workload("cp4_t8_h2_r2048_fp16", cp_size=4, num_tokens=8, num_heads=2, kv_lora_rank=2048, dtype="float16"),
    # test_helix_postprocess_large_inputs
    Workload("cp16_t16_h64_r512_fp16", cp_size=16, num_tokens=16, num_heads=64, kv_lora_rank=512, dtype="float16"),
    Workload("cp16_t16_h64_r512_bf16", cp_size=16, num_tokens=16, num_heads=64, kv_lora_rank=512, dtype="bfloat16"),
]

QUICK_WORKLOADS = [
    Workload("cp8_t16_h4_r128_fp16", cp_size=8, num_tokens=16, num_heads=4, kv_lora_rank=128, dtype="float16"),
    Workload("cp16_t32_h8_r256_bf16", cp_size=16, num_tokens=32, num_heads=8, kv_lora_rank=256, dtype="bfloat16"),
    Workload("cp16_t16_h64_r512_fp16", cp_size=16, num_tokens=16, num_heads=64, kv_lora_rank=512, dtype="float16"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    cp_size = workload.cp_size
    num_tokens = workload.num_tokens
    num_heads = workload.num_heads
    kv_lora_rank = workload.kv_lora_rank
    dtype = getattr(torch, workload.dtype)

    gathered_o_init = torch.empty(
        cp_size, num_tokens, num_heads, kv_lora_rank, dtype=dtype, device=device
    ).uniform_(-1, 1)

    gathered_stats = torch.empty(
        cp_size, num_tokens, num_heads, 2, dtype=torch.float32, device=device
    )
    gathered_o_max = torch.max(gathered_o_init, dim=-1, keepdim=True)[0]
    gathered_stats[..., 0] = gathered_o_max[..., 0]
    gathered_stats[..., 1] = torch.sum(torch.exp(gathered_o_init - gathered_o_max), dim=-1)

    gathered_o = gathered_o_init.view(cp_size, num_tokens, num_heads * kv_lora_rank)

    return {
        "gathered_o": gathered_o,
        "gathered_stats": gathered_stats,
        "kv_lora_rank": kv_lora_rank,
    }
