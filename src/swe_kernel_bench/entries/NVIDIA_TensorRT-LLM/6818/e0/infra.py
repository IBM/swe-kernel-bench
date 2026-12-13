# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# End upstream legal notices.

"""Workloads for the fused MoE default-routing (softmax -> top-K) kernel."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    num_experts: int
    top_k: int
    dtype: torch.dtype


# All shapes/dtypes come from the fused-MoE tests that instantiate
# DefaultMoeRoutingMethod, i.e. the routing method whose apply() dispatches to
# this op:
#
#  * num_experts=72, dtype=bfloat16, top_k=2 and top_k=6, over the token counts
#    [128, 256, 384, 512, 1024, 2048, 4096, 8192] -- the parametrization shared by
#    test_fused_moe_fp8_blockwise_deepgemm (TOP_K=2) and
#    test_fused_moe_fp8_blockwise_cute_dsl (TOP_K=6). NUM_EXPERTS=72 with TOP_K=6
#    is also the test_fused_moe_alltoall config.
#  * num_experts in {3, 8}, top_k=2, dtype in {float16, bfloat16}, SEQ_LEN=8 --
#    the small end of test_fused_moe's own parametrization.
#
# The experts=512 leg of test_fused_moe is deliberately absent: DefaultMoeRoutingMethod
# sends num_experts > 128 to apply_pytorch, so the kernel is never dispatched there.
FULL_WORKLOADS = [
    # test_fused_moe: SEQ_LEN=8, experts in {3, 8}, TOP_K=2, fp16/bf16.
    Workload("t8_e3_k2_fp16", num_tokens=8, num_experts=3, top_k=2, dtype=torch.float16),
    Workload("t8_e8_k2_bf16", num_tokens=8, num_experts=8, top_k=2, dtype=torch.bfloat16),
    # fp8_blockwise_deepgemm: experts=72, TOP_K=2, bf16, seq_len sweep.
    Workload("t128_e72_k2_bf16", num_tokens=128, num_experts=72, top_k=2, dtype=torch.bfloat16),
    Workload("t512_e72_k2_bf16", num_tokens=512, num_experts=72, top_k=2, dtype=torch.bfloat16),
    Workload("t2048_e72_k2_bf16", num_tokens=2048, num_experts=72, top_k=2, dtype=torch.bfloat16),
    Workload("t8192_e72_k2_bf16", num_tokens=8192, num_experts=72, top_k=2, dtype=torch.bfloat16),
    # fp8_blockwise_cute_dsl / alltoall: experts=72, TOP_K=6, bf16, seq_len sweep.
    Workload("t128_e72_k6_bf16", num_tokens=128, num_experts=72, top_k=6, dtype=torch.bfloat16),
    Workload("t384_e72_k6_bf16", num_tokens=384, num_experts=72, top_k=6, dtype=torch.bfloat16),
    Workload("t1024_e72_k6_bf16", num_tokens=1024, num_experts=72, top_k=6, dtype=torch.bfloat16),
    Workload("t2048_e72_k6_bf16", num_tokens=2048, num_experts=72, top_k=6, dtype=torch.bfloat16),
    Workload("t4096_e72_k6_bf16", num_tokens=4096, num_experts=72, top_k=6, dtype=torch.bfloat16),
    Workload("t8192_e72_k6_bf16", num_tokens=8192, num_experts=72, top_k=6, dtype=torch.bfloat16),
]

QUICK_WORKLOADS = [
    Workload("t8_e8_k2_bf16", num_tokens=8, num_experts=8, top_k=2, dtype=torch.bfloat16),
    Workload("t2048_e72_k6_bf16", num_tokens=2048, num_experts=72, top_k=6, dtype=torch.bfloat16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # The fused-MoE tests draw router_logits as torch.randn((num_tokens, num_experts)),
    # but in the low-precision dtypes those tests use (bfloat16 at 72 experts) randn
    # puts a genuine tie on the top-K boundary in a few percent of rows, and the order
    # of equal elements is unpredictable, so which of the tied experts is selected is
    # ambiguous rather than wrong. Each row is therefore drawn as a random permutation
    # of 0..num_experts-1 cast to the input dtype -- the same uniform-random-ranking
    # values, made exactly representable and distinct -- which is how the routing-op
    # test (gen_unique_logits) keeps top-K unambiguous, for the stated reason:
    # "Because the order of equal elements is unpredictable, we use unique data to
    # prevent any ambiguity."
    num_tokens, num_experts = workload.num_tokens, workload.num_experts
    rows = torch.argsort(torch.rand(num_tokens, num_experts, device=device), dim=-1)
    router_logits = rows.to(workload.dtype)
    return {"router_logits": router_logits, "top_k": workload.top_k}
