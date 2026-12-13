# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# End upstream legal notices.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    num_experts: int
    top_k: int
    dtype: torch.dtype


_DTYPE_TAG = {
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
}


def _wl(num_tokens: int, num_experts: int, top_k: int,
        dtype: torch.dtype) -> Workload:
    name = (f"t{num_tokens}_e{num_experts}_k{top_k}_{_DTYPE_TAG[dtype]}")
    return Workload(name,
                    num_tokens=num_tokens,
                    num_experts=num_experts,
                    top_k=top_k,
                    dtype=dtype)


# Shapes/dtypes from the PR's unit test parametrization
# (tests/unittest/_torch/modules/test_moe_routing.py::
#  test_customized_renormalize_moe_routing):
#   num_tokens in [1, 30, 2000], top_k in [2, 8],
#   num_experts in [8, 67, 128], dtype in [bfloat16, float32, float16]
FULL_WORKLOADS = [
    _wl(1, 8, 2, torch.bfloat16),
    _wl(30, 8, 2, torch.bfloat16),
    _wl(2000, 8, 2, torch.bfloat16),
    _wl(2000, 67, 2, torch.bfloat16),
    _wl(2000, 128, 2, torch.bfloat16),
    _wl(2000, 128, 8, torch.bfloat16),
    _wl(2000, 67, 8, torch.float16),
    _wl(2000, 128, 8, torch.float16),
    _wl(2000, 128, 2, torch.float32),
    _wl(2000, 128, 8, torch.float32),
    _wl(30, 67, 8, torch.float32),
]

QUICK_WORKLOADS = [
    _wl(30, 8, 2, torch.bfloat16),
    _wl(2000, 128, 8, torch.bfloat16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Mirrors gen_unique_logits() in the PR's unit test: each row is a
    # permutation of 0..num_experts-1 cast to `dtype`.  The values within a row
    # are unique so that the top-k selection order is unambiguous (the routing
    # kernel and torch.topk may break ties differently).
    num_tokens = workload.num_tokens
    num_experts = workload.num_experts
    rows = [
        torch.randperm(num_experts, device=device) for _ in range(num_tokens)
    ]
    router_logits = torch.stack(rows).to(workload.dtype)
    return {"router_logits": router_logits, "top_k": workload.top_k}
