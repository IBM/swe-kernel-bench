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
#
# End upstream legal notices.

# Workload definitions and input construction for the MoE unpermute+reduce benchmark.
#
# Shapes follow the PR's own benchmark (benchmarks/kernels/benchmark_moe_permute_unpermute.py,
# default Mixtral-8x7B config: n_expert=8, hidden=4096, topk=2, batch sizes
# 1..4096) and its test (tests/kernels/moe/test_moe_permute_unpermute.py:
# n_token in {1,33,64,222,1024,2048,3000,5000}, n_hidden in {2048,4096,7168},
# n_expert in {16,64}, topk in {2,4,6,8}, dtype in {float16, bfloat16}).
from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    n_token: int
    n_hidden: int
    n_expert: int
    topk: int
    dtype: torch.dtype = torch.bfloat16


FULL_WORKLOADS = [
    # Mixtral-8x7B shape sweep from the PR benchmark (E=8, hidden=4096, topk=2).
    Workload("mixtral_t64_h4096_e8_k2", n_token=64, n_hidden=4096, n_expert=8,
             topk=2, dtype=torch.bfloat16),
    Workload("mixtral_t512_h4096_e8_k2", n_token=512, n_hidden=4096, n_expert=8,
             topk=2, dtype=torch.bfloat16),
    Workload("mixtral_t4096_h4096_e8_k2", n_token=4096, n_hidden=4096,
             n_expert=8, topk=2, dtype=torch.bfloat16),
    # Test-file shapes: larger expert count / topk, deepseek-ish hidden size.
    Workload("t1024_h7168_e64_k6", n_token=1024, n_hidden=7168, n_expert=64,
             topk=6, dtype=torch.bfloat16),
    Workload("t2048_h2048_e16_k4", n_token=2048, n_hidden=2048, n_expert=16,
             topk=4, dtype=torch.float16),
    Workload("t3000_h4096_e64_k8", n_token=3000, n_hidden=4096, n_expert=64,
             topk=8, dtype=torch.float16),
    Workload("t222_h2048_e16_k2", n_token=222, n_hidden=2048, n_expert=16,
             topk=2, dtype=torch.bfloat16),
]

QUICK_WORKLOADS = [
    Workload("mixtral_t512_h4096_e8_k2", n_token=512, n_hidden=4096, n_expert=8,
             topk=2, dtype=torch.bfloat16),
    Workload("t222_h2048_e16_k2", n_token=222, n_hidden=2048, n_expert=16,
             topk=2, dtype=torch.bfloat16),
]


def _fused_topk(gating_output: torch.Tensor, topk: int):
    """Pure-torch stand-in for vllm's `fused_topk` (softmax + topk, no
    renormalization), including its `token_expert_indices` output which numbers
    the expanded rows as `k_idx * n_token + token_row`."""
    n_token, n_expert = gating_output.shape
    probs = torch.softmax(gating_output.float(), dim=-1)
    topk_weights, topk_ids = torch.topk(probs, topk, dim=-1)
    topk_weights = topk_weights.to(torch.float32).contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    token_expert_indices = (
        torch.arange(topk, device=gating_output.device, dtype=torch.int32).view(1, topk)
        * n_token
        + torch.arange(n_token, device=gating_output.device,
                       dtype=torch.int32).view(n_token, 1))
    return topk_weights, topk_ids, token_expert_indices.contiguous()


def _build_permutation(topk_ids: torch.Tensor,
                       token_expert_indices: torch.Tensor,
                       n_expert: int):
    """Expert-sort the expanded rows and build the maps both implementations need.

    Mirrors `torch_permute` in the PR's test for the `align_block_size=None`
    case: a stable sort of the flattened topk_ids gives the destination order,
    `expert_first_token_offset` is the per-expert prefix sum of that order, and
    `src_row_id2dst_row_id_map` is the inverse map indexed by expanded source
    row id. `inv_perm` is the equivalent inverse permutation of the row-major
    expanded row ids, as produced by `_moe_permute`.
    """
    n_token, topk = topk_ids.shape
    device = topk_ids.device

    flat_ids = topk_ids.flatten().long()
    _, sorted_indices = torch.sort(flat_ids, stable=True)
    sorted_topk_ids = flat_ids[sorted_indices]

    # dst row -> expanded source row id (k_idx * n_token + token_row)
    dst_row_id2src_row_id_map = token_expert_indices.flatten()[sorted_indices]
    _, src2dst_idx = torch.sort(dst_row_id2src_row_id_map)
    src_row_id2dst_row_id_map = torch.arange(
        0, n_token * topk, device=device,
        dtype=torch.int32)[src2dst_idx].reshape((n_token, topk))

    # inverse permutation over the row-major expanded ids (token * topk + k)
    inv_perm = torch.argsort(sorted_indices).to(torch.int64)

    counts = torch.bincount(sorted_topk_ids, minlength=n_expert)[:n_expert]
    expert_first_token_offset = torch.zeros(n_expert + 1,
                                            dtype=torch.int64,
                                            device=device)
    expert_first_token_offset[1:] = torch.cumsum(counts, dim=0)

    return src_row_id2dst_row_id_map, expert_first_token_offset, inv_perm


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    n_token = workload.n_token
    n_hidden = workload.n_hidden
    n_expert = workload.n_expert
    topk = workload.topk
    dtype = workload.dtype

    # Routing, as the PR benchmark does it.
    gating_output = torch.randn(n_token, n_expert, dtype=torch.float32,
                               device=device)
    topk_weights, topk_ids, token_expert_indices = _fused_topk(
        gating_output, topk)

    (src_row_id2dst_row_id_map, expert_first_token_offset,
     inv_perm) = _build_permutation(topk_ids, token_expert_indices, n_expert)

    # The expanded grouped-GEMM output that gets reduced: same shape/dtype as
    # the permuted activations, standing in for the second GEMM's result.
    permuted_hidden_states = torch.randn(n_token * topk, n_hidden,
                                        dtype=torch.float32,
                                        device=device).to(dtype)

    return {
        "permuted_hidden_states": permuted_hidden_states,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "src_row_id2dst_row_id_map": src_row_id2dst_row_id_map,
        "expert_first_token_offset": expert_first_token_offset,
        "inv_perm": inv_perm,
        "topk": topk,
        "n_expert": n_expert,
        "n_local_expert": n_expert,
    }
