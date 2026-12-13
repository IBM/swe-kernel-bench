# Upstream legal notices.
# Copyright 2023-2024 SGLang Team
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

"""Workloads for the EP MoE pre-reorder scatter.

Shapes/dtypes follow sgl-kernel/benchmark/bench_moe_ep_pre_reorder.py from the
PR: fp32 activations, topk=8, expert range [0, 255], batch sizes 64..4096, and
the hidden sizes the PR's own measurement tables sweep (1024, 4096, 8192).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    hidden_size: int = 4096
    topk: int = 8
    start_expert_id: int = 0
    end_expert_id: int = 255
    use_per_token_if_dynamic: bool = True


_BATCH_SIZES = [64, 128, 256, 512, 640, 768, 1024, 2048, 4096]
_HIDDEN_SIZES = [1024, 4096, 8192]

FULL_WORKLOADS = [
    Workload(f"bs{bs}_h{h}_topk8", batch_size=bs, hidden_size=h)
    for h in _HIDDEN_SIZES
    for bs in _BATCH_SIZES
]

QUICK_WORKLOADS = [
    Workload("bs64_h1024_topk8", batch_size=64, hidden_size=1024),
    Workload("bs512_h4096_topk8", batch_size=512, hidden_size=4096),
    Workload("bs4096_h8192_topk8", batch_size=4096, hidden_size=8192),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = torch.float32
    bs = workload.batch_size
    hidden_size = workload.hidden_size
    topk = workload.topk
    start_expert_id = workload.start_expert_id
    end_expert_id = workload.end_expert_id

    input_ = torch.randn(bs, hidden_size, dtype=dtype, device=device)
    gateup_input = torch.zeros(bs * topk, hidden_size, dtype=dtype, device=device)
    # In the real EP MoE pipeline src2dst is a permutation of [0, bs*topk)
    # produced by compute_src2dst_triton_kernel; draw one so that every
    # destination row is written by exactly one (token, slot) pair.
    src2dst = torch.randperm(bs * topk, device=device, dtype=torch.int64).to(
        torch.int32
    ).view(bs, topk)
    topk_ids = torch.randint(
        start_expert_id,
        end_expert_id + 1,
        (bs, topk),
        dtype=torch.int32,
        device=device,
    )
    # per-expert scaling indexes a1_scales by (expert_id - start_expert_id);
    # per-token scaling indexes it by token index, so size it to cover both.
    n_scales = max(end_expert_id - start_expert_id + 1, bs)
    a1_scales = torch.rand(n_scales, dtype=torch.float32, device=device) + 0.5

    return {
        "input_tensor": input_,
        "gateup_input": gateup_input,
        "src2dst": src2dst,
        "topk_ids": topk_ids,
        "a1_scales": a1_scales,
        "start_expert_id": start_expert_id,
        "end_expert_id": end_expert_id,
        "topk": topk,
        "use_per_token_if_dynamic": workload.use_per_token_if_dynamic,
    }
