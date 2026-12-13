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

"""Workloads for helix post-processing with the cp_dim=2 layout.

Shapes and input construction follow the native=True parameterizations of
tests/unittest/_torch/thop/parallel/test_helix_postprocess.py:
  basic:      (cp_size, num_tokens, num_heads, kv_lora_rank, scale, dtype)
              (4, 8, 2, 64, 1.0), (8, 16, 4, 128, 0.5), (16, 32, 8, 256, 2.0)
              in both float16 and bfloat16
  edge cases: (1, 1, 1, 16, 1.0), (256, 1, 1, 16, 1.0), (128, 1, 1, 16, 1.0),
              (4, 8, 1, 16, 1.0) in float16
  large:      (16, 16, 64, 512, 1.0) in float16 and bfloat16

gathered_o is uniform in [-1, 1) and gathered_stats is derived from it exactly
as the test does: stats[..., 0] is the row max over kv_lora_rank and
stats[..., 1] is sum(exp(o - max)) over kv_lora_rank, i.e. genuine softmax
statistics, which is what the log-sum-exp correction assumes.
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
    scale: float
    dtype: str


FULL_WORKLOADS = [
    # test_helix_postprocess_basic, native=True
    Workload("cp4_t8_h2_r64_fp16", cp_size=4, num_tokens=8, num_heads=2,
             kv_lora_rank=64, scale=1.0, dtype="float16"),
    Workload("cp8_t16_h4_r128_fp16", cp_size=8, num_tokens=16, num_heads=4,
             kv_lora_rank=128, scale=0.5, dtype="float16"),
    Workload("cp16_t32_h8_r256_fp16", cp_size=16, num_tokens=32, num_heads=8,
             kv_lora_rank=256, scale=2.0, dtype="float16"),
    Workload("cp4_t8_h2_r64_bf16", cp_size=4, num_tokens=8, num_heads=2,
             kv_lora_rank=64, scale=1.0, dtype="bfloat16"),
    Workload("cp8_t16_h4_r128_bf16", cp_size=8, num_tokens=16, num_heads=4,
             kv_lora_rank=128, scale=0.5, dtype="bfloat16"),
    Workload("cp16_t32_h8_r256_bf16", cp_size=16, num_tokens=32, num_heads=8,
             kv_lora_rank=256, scale=2.0, dtype="bfloat16"),
    # test_helix_postprocess_edge_cases, native=True
    Workload("cp1_t1_h1_r16_fp16", cp_size=1, num_tokens=1, num_heads=1,
             kv_lora_rank=16, scale=1.0, dtype="float16"),
    Workload("cp256_t1_h1_r16_fp16", cp_size=256, num_tokens=1, num_heads=1,
             kv_lora_rank=16, scale=1.0, dtype="float16"),
    Workload("cp128_t1_h1_r16_fp16", cp_size=128, num_tokens=1, num_heads=1,
             kv_lora_rank=16, scale=1.0, dtype="float16"),
    Workload("cp4_t8_h1_r16_fp16", cp_size=4, num_tokens=8, num_heads=1,
             kv_lora_rank=16, scale=1.0, dtype="float16"),
    # test_helix_postprocess_large_inputs, native=True
    Workload("cp16_t16_h64_r512_fp16", cp_size=16, num_tokens=16, num_heads=64,
             kv_lora_rank=512, scale=1.0, dtype="float16"),
    Workload("cp16_t16_h64_r512_bf16", cp_size=16, num_tokens=16, num_heads=64,
             kv_lora_rank=512, scale=1.0, dtype="bfloat16"),
]

QUICK_WORKLOADS = [
    Workload("cp4_t8_h2_r64_fp16", cp_size=4, num_tokens=8, num_heads=2,
             kv_lora_rank=64, scale=1.0, dtype="float16"),
    Workload("cp16_t32_h8_r256_bf16", cp_size=16, num_tokens=32, num_heads=8,
             kv_lora_rank=256, scale=2.0, dtype="bfloat16"),
    Workload("cp16_t16_h64_r512_fp16", cp_size=16, num_tokens=16, num_heads=64,
             kv_lora_rank=512, scale=1.0, dtype="float16"),
]

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = _DTYPES[workload.dtype]

    # Native layout: [num_tokens, num_heads, cp_size, kv_lora_rank]
    gathered_o = torch.empty(
        workload.num_tokens,
        workload.num_heads,
        workload.cp_size,
        workload.kv_lora_rank,
        dtype=dtype,
        device=device,
    ).uniform_(-1, 1)

    # gathered_stats: [num_tokens, num_heads, cp_size, 2]
    gathered_stats = torch.empty(
        workload.num_tokens,
        workload.num_heads,
        workload.cp_size,
        2,
        dtype=torch.float32,
        device=device,
    )
    gathered_o_max = torch.max(gathered_o, dim=-1, keepdim=True)[0]
    gathered_stats[..., 0] = gathered_o_max[..., 0]
    gathered_o_sum = torch.sum(torch.exp(gathered_o - gathered_o_max), dim=-1)
    gathered_stats[..., 1] = gathered_o_sum

    return {
        "gathered_o": gathered_o,
        "gathered_stats": gathered_stats,
        "scale": workload.scale,
        "cp_dim": 2,
    }
