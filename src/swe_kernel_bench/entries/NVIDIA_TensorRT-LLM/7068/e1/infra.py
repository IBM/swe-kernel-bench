# Upstream legal notices.
# Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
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

"""Workload definitions for last-dim top-k over MoE router logits."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    input_length: int
    k: int
    dtype: torch.dtype


# The full num_tokens x num_experts x top_k x dtype matrix parametrized by
# tests/unittest/_torch/modules/test_moe_routing.py:83-87 (num_tokens=[30],
# top_k=[2, 8], num_experts=[8, 67, 128], dtype=[bfloat16, float32, float16]),
# which is the regime the fast path is dispatched for (input_length <= 128,
# k <= 8, largest). num_experts=8 is only combined with k=2 and k=8, both of
# which are <= 8, so every cell is a legal dispatch.
FULL_WORKLOADS = [
    Workload(f"t30_e{e}_k{k}_{name}", batch_size=30, input_length=e, k=k, dtype=dtype)
    for dtype, name in (
        (torch.bfloat16, "bf16"),
        (torch.float32, "fp32"),
        (torch.float16, "fp16"),
    )
    for e in (8, 67, 128)
    for k in (2, 8)
]

QUICK_WORKLOADS = [
    Workload("t30_e128_k8_fp32", batch_size=30, input_length=128, k=8, dtype=torch.float32),
    Workload("t30_e128_k8_bf16", batch_size=30, input_length=128, k=8, dtype=torch.bfloat16),
    Workload("t30_e67_k2_fp16", batch_size=30, input_length=67, k=2, dtype=torch.float16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Mirrors gen_unique_logits() in tests/unittest/_torch/modules/test_moe_routing.py:
    # each row is a permutation of [0, num_experts), so all values within a row are
    # distinct and the top-k selection is unambiguous.
    logits = torch.empty(
        (workload.batch_size, workload.input_length), dtype=workload.dtype, device=device
    )
    for i in range(workload.batch_size):
        row = torch.randperm(workload.input_length, device=device)
        logits[i] = row.to(workload.dtype)

    return {
        "input": logits,
        "k": workload.k,
        "is_largest": True,
    }
