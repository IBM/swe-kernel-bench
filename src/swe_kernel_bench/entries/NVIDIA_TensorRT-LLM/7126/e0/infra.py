# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    max_token_num: int
    hidden_size: int
    dtype: torch.dtype
    use_tokens_per_batch: bool
    real_token_num: Optional[int] = None


# tokens_per_batch marks how many leading rows of each [max_token_num, hidden] batch hold
# real tokens; the rest is padding. The new kernel skips those padded rows entirely, while
# the pre-PR reduction has no masking concept and reduces the whole buffer (exactly as at the
# production call site, where recv_expert_count is a genuinely partial per-expert count and
# the padded tail of the [experts, max_tokens, hidden] buffer is reduced for nothing). Skipping
# the padding is therefore part of the optimization, so the masked workloads carry the real
# partial counts the PR uses and NOT max_token_num.
#
# Consequence: the kernel writes only the leading real_token_num rows of its output, so the
# padded rows are undefined and only the meaningful prefix is comparable. Both impls slice that
# prefix (a view, no compute either side), which is the same restriction the PR's own accuracy
# test applies before asserting — it masks both results by tokens_per_batch. A uniform count per
# batch keeps that prefix a fixed shape, so it is the mask shape used throughout.
FULL_WORKLOADS = [
    # Accuracy shapes from the PR's accuracy test. The masked cases there draw
    # tokens_per_batch with torch.randint(0, max_token_num + 1) per batch; a single uniform
    # partial count is used instead so the comparable prefix has one well-defined shape.
    Workload("b1_m64_n7168_bf16", 1, 64, 7168, torch.bfloat16, False),
    Workload("b1_m64_n7168_fp16", 1, 64, 7168, torch.float16, False),
    Workload("b1_m64_n7168_bf16_mask", 1, 64, 7168, torch.bfloat16, True, 32),
    Workload("b1_m64_n4096_bf16_mask", 1, 64, 4096, torch.bfloat16, True, 32),
    Workload("b8_m512_n7168_bf16", 8, 8 * 64, 7168, torch.bfloat16, False),
    Workload("b8_m512_n7168_bf16_mask", 8, 8 * 64, 7168, torch.bfloat16, True, 256),
    Workload("b16_m1024_n7168_bf16_mask", 16, 16 * 64, 7168, torch.bfloat16, True, 512),
    Workload("b32_m2048_n7168_bf16_mask", 32, 32 * 64, 7168, torch.bfloat16, True, 1024),
    # Performance shapes from the PR's performance test:
    # [local_experts_num, ranks_num * max_token_num_per_rank, hidden_size], with the masked
    # cases using real_token_num = max_token_num_per_rank = 64, as the test does.
    Workload("perf_b32_m512_n7168_bf16", 32, 8 * 64, 7168, torch.bfloat16, False),
    Workload("perf_b32_m512_n7168_bf16_mask", 32, 8 * 64, 7168, torch.bfloat16, True, 64),
    Workload("perf_b16_m1024_n7168_bf16", 16, 16 * 64, 7168, torch.bfloat16, False),
    Workload("perf_b16_m1024_n7168_bf16_mask", 16, 16 * 64, 7168, torch.bfloat16, True, 64),
    Workload("perf_b8_m2048_n7168_bf16", 8, 32 * 64, 7168, torch.bfloat16, False),
    Workload("perf_b8_m2048_n7168_bf16_mask", 8, 32 * 64, 7168, torch.bfloat16, True, 64),
]

QUICK_WORKLOADS = [
    Workload("b1_m64_n7168_bf16", 1, 64, 7168, torch.bfloat16, False),
    Workload("b1_m64_n7168_fp16", 1, 64, 7168, torch.float16, False),
    Workload("b8_m512_n7168_bf16_mask", 8, 8 * 64, 7168, torch.bfloat16, True, 256),
    Workload("perf_b32_m512_n7168_bf16_mask", 32, 8 * 64, 7168, torch.bfloat16, True, 64),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    if workload.batch_size == 1:
        input_shape = (workload.max_token_num, workload.hidden_size)
    else:
        input_shape = (workload.batch_size, workload.max_token_num, workload.hidden_size)

    input_tensor = torch.randn(input_shape, dtype=workload.dtype, device=device)

    tokens_per_batch = None
    if workload.use_tokens_per_batch:
        # torch.zeros then tokens_per_batch[:] = real_token_num, as the PR's performance test does.
        tokens_per_batch = torch.zeros((workload.batch_size,), device=device, dtype=torch.int32)
        tokens_per_batch[:] = workload.real_token_num

    # real_token_num restricts the returned/compared region to the rows the mask marks as real;
    # it is None (whole tensor) whenever there is no mask. Both impls apply it identically as a
    # view after their own compute, so it adds no work to either side.
    return {
        "input_tensor": input_tensor,
        "tokens_per_batch": tokens_per_batch,
        "real_token_num": workload.real_token_num if workload.use_tokens_per_batch else None,
    }
