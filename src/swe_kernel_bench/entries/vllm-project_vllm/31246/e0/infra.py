# Upstream legal notices.
# Copyright (c) 2024, The vLLM team.
# SPDX-FileCopyrightText: Copyright (c) 1993-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
# Upstream attribution: NVIDIA/TensorRT-LLM.
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

# Workloads for the fused MoE top-k sigmoid router kernel.
#
# Shapes and dtypes follow benchmarks/kernels/benchmark_fused_topk.py
# (num_tokens = 2**i for i in range(0, 8, 2) -> {1,4,16,64}, num_experts in
# {16,32,64,128,256,512}, topk in {3,4}, hidden_size=1024, renormalize=True,
# dtype=bfloat16) and tests/kernels/moe/test_fused_topk.py (num_tokens in
# {1,33,56}, hidden_size in {1024,2048}, num_experts in {6,16}, topk in {3,4},
# renormalize in {True,False}, dtype in {bfloat16, half, float32}).
#
# Every benchmark-derived configuration keeps the benchmark's bfloat16 dtype.
# The half and float32 configurations are the test's own {6,16}-expert family,
# which is the only place the PR parametrizes those dtypes.
#
# Tie handling in generate_inputs(): the kernel breaks equal sigmoid scores
# toward the lower expert index (`other_max == max_val && other_expert < expert`,
# csrc/moe/topk_softmax_kernels.cu @ pr-31246), while `torch.topk` -- the
# reference the PR compares against -- defines no order among equal scores. The
# PR's test demands exact expert-id equality (atol=0, rtol=0), so a row
# containing duplicate scores among its top ones is ambiguous rather than wrong:
# a duplicate *within* the top-k leaves the order of the returned experts
# arbitrary, and a tie at the k-th/(k+1)-th boundary leaves the selected set
# arbitrary. In bfloat16 (8 significand bits) `torch.randn` logits make one of
# those hold in roughly 1% (6 experts) to 20% (512 experts) of rows, which would
# make correctness seed-dependent. generate_inputs() therefore draws
# `torch.randn` exactly as the PR does and resamples only the affected rows,
# until the top-(k+1) scores are pairwise distinct in every row (converges in at
# most ~4 passes). The distribution, dtype, value range and shape are the PR's;
# the draw is merely conditioned on the selection being well defined, so both
# implementations have a single correct answer. No shape, expert count, topk,
# renormalize flag, dtype or tolerance is altered.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    num_experts: int
    topk: int
    renormalize: bool = True
    hidden_size: int = 1024
    dtype: torch.dtype = torch.bfloat16


FULL_WORKLOADS = [
    # benchmark_fused_topk.py grid: bfloat16, hidden_size=1024, renormalize=True.
    Workload("t1_e16_k3_bf16", num_tokens=1, num_experts=16, topk=3),
    Workload("t4_e32_k4_bf16", num_tokens=4, num_experts=32, topk=4),
    Workload("t1_e256_k4_bf16", num_tokens=1, num_experts=256, topk=4),
    Workload("t16_e64_k3_bf16", num_tokens=16, num_experts=64, topk=3),
    Workload("t16_e128_k4_bf16", num_tokens=16, num_experts=128, topk=4),
    Workload("t64_e256_k4_bf16", num_tokens=64, num_experts=256, topk=4),
    Workload("t64_e512_k4_bf16", num_tokens=64, num_experts=512, topk=4),
    # test_fused_topk.py shapes. num_experts=6 is neither a power of 2 nor a
    # multiple of 64, so it is the configuration that falls through the
    # launcher's switch to the moeSigmoid + moeTopK workspace path.
    Workload("t33_e6_k3_bf16", num_tokens=33, num_experts=6, topk=3),
    Workload("t56_e6_k4_fp16", num_tokens=56, num_experts=6, topk=4, dtype=torch.float16),
    Workload("t33_e16_k3_fp32", num_tokens=33, num_experts=16, topk=3, dtype=torch.float32),
    Workload(
        "t56_e16_k4_norenorm_fp32",
        num_tokens=56,
        num_experts=16,
        topk=4,
        renormalize=False,
        hidden_size=2048,
        dtype=torch.float32,
    ),
]

QUICK_WORKLOADS = [
    Workload("t16_e64_k3_bf16", num_tokens=16, num_experts=64, topk=3),
    Workload("t33_e6_k3_bf16", num_tokens=33, num_experts=6, topk=3),
]


def _has_ambiguous_topk(gating_output: torch.Tensor, topk: int) -> torch.Tensor:
    """Rows where the top-k selection or its order is not uniquely determined.

    Sigmoid is strictly monotonic, so a tie among scores is exactly a duplicate
    among the reduced-precision logits. Two kinds of tie make the comparison
    ambiguous, and both must be excluded:

    * a duplicate *within* the top-k, which leaves the order of the returned
      experts arbitrary (the harness compares the id tensors elementwise); and
    * a tie at the k-th/(k+1)-th boundary, which leaves the selected *set*
      arbitrary.

    So the requirement is simply that the top-(k+1) scores be pairwise distinct,
    which (the scores being sorted) means every adjacent pair differs.
    """
    num_experts = gating_output.size(-1)
    scores = torch.sigmoid(gating_output.float())
    ordered, _ = torch.sort(scores, dim=-1, descending=True)
    # Compare adjacent pairs over the top-k, plus the boundary pair when there
    # is an expert beyond the top-k that could displace the k-th.
    limit = min(topk + 1, num_experts)
    return (ordered[:, 1:limit] == ordered[:, : limit - 1]).any(dim=-1)


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    hidden_states = torch.randn(
        (workload.num_tokens, workload.hidden_size),
        dtype=workload.dtype,
        device=device,
    )
    gating_output = torch.randn(
        (workload.num_tokens, workload.num_experts),
        dtype=workload.dtype,
        device=device,
    )

    # Redraw only the rows whose top-k selection or ordering is tied, so every
    # row has one correct answer. Converges in a handful of passes.
    for _ in range(100):
        tied = _has_ambiguous_topk(gating_output, workload.topk)
        num_tied = int(tied.sum())
        if num_tied == 0:
            break
        gating_output[tied] = torch.randn(
            (num_tied, workload.num_experts),
            dtype=workload.dtype,
            device=device,
        )

    return {
        "hidden_states": hidden_states,
        "gating_output": gating_output,
        "topk": workload.topk,
        "renormalize": workload.renormalize,
    }
