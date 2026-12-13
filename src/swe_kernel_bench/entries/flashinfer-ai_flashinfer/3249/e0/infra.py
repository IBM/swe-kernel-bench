# Upstream legal notices.
# Copyright (c) 2024 by FlashInfer team.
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

"""Workloads for the BGMV MoE shrink (LoRA-A projection) kernel.

Shapes come from the PR's own benchmark configurations
(benchmarks/bench_bgmv_moe.py CONFIGS: all 14 entries, i.e. LargeMoE hidden=3072
and Nemotron-Nano-3-30B-A3B hidden=2688, rank=32, 128 experts, top_k=2, 8 LoRAs,
bf16, num_tokens in {1, 4, 8, 32, 256, 512, 1024}) plus points from the grid the
correctness test sweeps (tests/moe/test_bgmv_moe.py: hidden in {768, 2048},
rank in {16, 32}, num_experts in {8, 64}, num_tokens in {1, 4, 32}, bf16/fp16,
with top_k=2, num_loras=4 and num_slices=1 fixed by that test).

Tensor construction mirrors generate_test_data() in both of those files. The
LoRA-A pointer table is built here rather than inside the timed call, matching
the PR benchmark, which fills it before defining its timed function.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_size: int
    rank: int
    num_experts: int
    top_k: int
    num_loras: int
    num_slices: int
    dtype: torch.dtype


# benchmarks/bench_bgmv_moe.py CONFIGS (decode + prefill regimes, both models),
# plus the test-sized configurations from tests/moe/test_bgmv_moe.py.
FULL_WORKLOADS = [
    # --- LargeMoE: hidden=3072, rank=32, 128 experts (GPT-OSS-120B) ---
    Workload("Decode-1tok-LargeMoE", 1, 3072, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Decode-4tok-LargeMoE", 4, 3072, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Decode-8tok-LargeMoE", 8, 3072, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Decode-32tok-LargeMoE", 32, 3072, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Prefill-256tok-LargeMoE", 256, 3072, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Prefill-512tok-LargeMoE", 512, 3072, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Prefill-1024tok-LargeMoE", 1024, 3072, 32, 128, 2, 8, 1, torch.bfloat16),
    # --- Nemotron-Nano-3-30B-A3B: hidden=2688, rank=32, 128 experts ---
    Workload("Decode-1tok-Nemotron", 1, 2688, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Decode-4tok-Nemotron", 4, 2688, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Decode-8tok-Nemotron", 8, 2688, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Decode-32tok-Nemotron", 32, 2688, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Prefill-256tok-Nemotron", 256, 2688, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Prefill-512tok-Nemotron", 512, 2688, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Prefill-1024tok-Nemotron", 1024, 2688, 32, 128, 2, 8, 1, torch.bfloat16),
    # --- test-sized configurations, from the test_shrink_correctness
    # parametrization (num_tokens 1/4/32, hidden 768/2048, rank 16/32,
    # experts 8/64, bf16 and fp16; top_k=2, num_loras=4, num_slices=1) ---
    Workload("Test-1tok-h768-r16-e8", 1, 768, 16, 8, 2, 4, 1, torch.bfloat16),
    Workload("Test-4tok-h768-r16-e8", 4, 768, 16, 8, 2, 4, 1, torch.bfloat16),
    Workload("Test-32tok-h2048-r32-e64", 32, 2048, 32, 64, 2, 4, 1, torch.bfloat16),
    Workload("Test-32tok-h2048-r32-e64-fp16", 32, 2048, 32, 64, 2, 4, 1, torch.float16),
    Workload("Test-4tok-h2048-r16-e64-fp16", 4, 2048, 16, 64, 2, 4, 1, torch.float16),
]

QUICK_WORKLOADS = [
    Workload("Test-4tok-h768-r16-e8", 4, 768, 16, 8, 2, 4, 1, torch.bfloat16),
    Workload("Test-32tok-h2048-r32-e64", 32, 2048, 32, 64, 2, 4, 1, torch.bfloat16),
    Workload("Test-32tok-h2048-r32-e64-fp16", 32, 2048, 32, 64, 2, 4, 1, torch.float16),
    Workload("Decode-8tok-LargeMoE", 8, 3072, 32, 128, 2, 8, 1, torch.bfloat16),
    Workload("Prefill-256tok-Nemotron", 256, 2688, 32, 128, 2, 8, 1, torch.bfloat16),
]


def _fill_w_ptr(
    w_ptr: torch.Tensor,
    weights: torch.Tensor,
    num_experts: int,
    slice_id: int,
) -> int:
    """Populate w_ptr[slice_id, 0:num_experts] with per-expert data pointers.

    Weight layout is [max_loras, num_experts, rank, feat]; returns the stride
    (in elements) between consecutive LoRA adapters. Host-side setup that the
    kernel's pointer indirection requires, done once before timing just as the
    PR's benchmark does.
    """
    base_ptr = weights.data_ptr()
    expert_stride_bytes = weights.stride(1) * weights.element_size()

    arange = torch.arange(num_experts, dtype=torch.int64, device=weights.device)
    w_ptr[slice_id, :num_experts] = arange * expert_stride_bytes + base_ptr

    return weights.stride(0)


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    """Build inputs exactly as the PR's test/benchmark generate_test_data() does."""
    num_tokens = workload.num_tokens
    hidden_size = workload.hidden_size
    rank = workload.rank
    num_experts = workload.num_experts
    top_k = workload.top_k
    num_loras = workload.num_loras
    num_slices = workload.num_slices
    dtype = workload.dtype

    num_pairs = num_tokens * top_k

    # Input activations, scaled by 0.1 as in the PR's data generator.
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device) * 0.1

    # LoRA-A weights: [max_loras, num_experts, rank, hidden_dim], scaled by 0.01.
    lora_a_weights = [
        torch.randn(
            num_loras, num_experts, rank, hidden_size, dtype=dtype, device=device
        )
        * 0.01
        for _ in range(num_slices)
    ]

    # Routing: each token is expanded to top_k (token, expert) pairs.
    sorted_token_ids = torch.arange(
        num_tokens, device=device, dtype=torch.int64
    ).repeat_interleave(top_k)
    expert_ids = torch.randint(
        0, num_experts, (num_pairs,), device=device, dtype=torch.int64
    )

    # Adapter per token; -1 means "no LoRA" and the pair is skipped. The test
    # generator draws from [-1, num_loras) and then forces the first half valid.
    lora_indices = torch.randint(
        -1, num_loras, (num_tokens,), device=device, dtype=torch.int64
    )
    if num_tokens // 2 > 0:
        lora_indices[: num_tokens // 2] = torch.randint(
            0, num_loras, (num_tokens // 2,), device=device, dtype=torch.int64
        )

    # Pointer table [num_slices, num_experts] over the LoRA-A weights, built
    # once here rather than inside the timed call: the PR's benchmark likewise
    # fills w_ptr_a / lora_stride_a before defining the timed cuda_fn, which
    # contains only the output zeroing and the shrink launch.
    w_ptr = torch.zeros(num_slices, num_experts, dtype=torch.int64, device=device)
    lora_stride = 0
    for s in range(num_slices):
        lora_stride = _fill_w_ptr(w_ptr, lora_a_weights[s], num_experts, s)

    return {
        "x": x,
        "lora_a_weights": lora_a_weights,
        "sorted_token_ids": sorted_token_ids,
        "expert_ids": expert_ids,
        "lora_indices": lora_indices,
        "num_experts": num_experts,
        "rank": rank,
        "w_ptr": w_ptr,
        "lora_stride": lora_stride,
    }
