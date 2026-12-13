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

"""Workloads for the BGMV MoE LoRA-B expand projection.

Shapes and the tensor construction follow the PR's own test
(tests/moe/test_bgmv_moe.py::generate_test_data) and benchmark
(benchmarks/bench_bgmv_moe.py::generate_test_data / CONFIGS).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_size: int  # feat_out of the LoRA-B projection ("wide")
    rank: int  # feat_in of the LoRA-B projection ("narrow")
    num_experts: int
    top_k: int
    num_loras: int
    num_slices: int
    dtype: torch.dtype
    # How lora_indices is drawn, matching whichever of the PR's two data
    # generators this workload comes from:
    #   "all_valid"  -> benchmarks/bench_bgmv_moe.py::generate_test_data,
    #                   torch.randint(0, num_loras): every token is routed
    #                   through a LoRA, so the kernel does the full amount of
    #                   work the PR's timing table reports.
    #   "some_unset" -> tests/moe/test_bgmv_moe.py::generate_test_data,
    #                   torch.randint(-1, num_loras) with the first half forced
    #                   valid: exercises the lora_id < 0 "no LoRA" skip path.
    routing: str = "all_valid"


# Test configurations (tests/moe/test_bgmv_moe.py::TestBgmvMoeExpand):
#   num_tokens in {1, 4, 32}, hidden_size in {768, 2048}, rank in {16, 32},
#   num_experts in {8, 64}, top_k=2, num_loras=4, num_slices=1,
#   dtype in {bfloat16, float16}.
# Benchmark configurations (benchmarks/bench_bgmv_moe.py::CONFIGS):
#   hidden_size in {3072 (LargeMoE), 2688 (Nemotron)}, rank=32,
#   num_experts=128, top_k=2, num_loras=8, num_slices=1, bfloat16,
#   num_tokens in {1, 4, 8, 32} (decode) and {256, 512, 1024} (prefill).
FULL_WORKLOADS = [
    # --- test-derived (small, reference-sized) ---
    Workload(
        "test_tok4_h768_r16_e8_bf16",
        num_tokens=4,
        hidden_size=768,
        rank=16,
        num_experts=8,
        top_k=2,
        num_loras=4,
        num_slices=1,
        dtype=torch.bfloat16,
        routing="some_unset",
    ),
    Workload(
        "test_tok32_h2048_r32_e64_bf16",
        num_tokens=32,
        hidden_size=2048,
        rank=32,
        num_experts=64,
        top_k=2,
        num_loras=4,
        num_slices=1,
        dtype=torch.bfloat16,
        routing="some_unset",
    ),
    Workload(
        "test_tok32_h2048_r32_e64_fp16",
        num_tokens=32,
        hidden_size=2048,
        rank=32,
        num_experts=64,
        top_k=2,
        num_loras=4,
        num_slices=1,
        dtype=torch.float16,
        routing="some_unset",
    ),
    # --- benchmark-derived: LargeMoE (hidden=3072, rank=32, 128 experts) ---
    Workload(
        "Decode-1tok-LargeMoE",
        num_tokens=1,
        hidden_size=3072,
        rank=32,
        num_experts=128,
        top_k=2,
        num_loras=8,
        num_slices=1,
        dtype=torch.bfloat16,
    ),
    Workload(
        "Decode-8tok-LargeMoE",
        num_tokens=8,
        hidden_size=3072,
        rank=32,
        num_experts=128,
        top_k=2,
        num_loras=8,
        num_slices=1,
        dtype=torch.bfloat16,
    ),
    Workload(
        "Decode-32tok-LargeMoE",
        num_tokens=32,
        hidden_size=3072,
        rank=32,
        num_experts=128,
        top_k=2,
        num_loras=8,
        num_slices=1,
        dtype=torch.bfloat16,
    ),
    Workload(
        "Prefill-256tok-LargeMoE",
        num_tokens=256,
        hidden_size=3072,
        rank=32,
        num_experts=128,
        top_k=2,
        num_loras=8,
        num_slices=1,
        dtype=torch.bfloat16,
    ),
    # --- benchmark-derived: Nemotron (hidden=2688, rank=32, 128 experts) ---
    Workload(
        "Decode-4tok-Nemotron",
        num_tokens=4,
        hidden_size=2688,
        rank=32,
        num_experts=128,
        top_k=2,
        num_loras=8,
        num_slices=1,
        dtype=torch.bfloat16,
    ),
    Workload(
        "Prefill-512tok-Nemotron",
        num_tokens=512,
        hidden_size=2688,
        rank=32,
        num_experts=128,
        top_k=2,
        num_loras=8,
        num_slices=1,
        dtype=torch.bfloat16,
    ),
    # --- multi-slice (tests/moe/test_bgmv_moe.py::test_multi_slice_w13) ---
    Workload(
        "test_multislice_tok8_h2048_r16_e8",
        num_tokens=8,
        hidden_size=2048,
        rank=16,
        num_experts=8,
        top_k=2,
        num_loras=4,
        num_slices=2,
        dtype=torch.bfloat16,
        routing="some_unset",
    ),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[0],  # test_tok4_h768_r16_e8_bf16
    FULL_WORKLOADS[1],  # test_tok32_h2048_r32_e64_bf16
    FULL_WORKLOADS[4],  # Decode-8tok-LargeMoE
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    """Build the expand-kernel inputs the way the PR's test/benchmark does.

    Mirrors tests/moe/test_bgmv_moe.py::generate_test_data:
      * activations scaled by 0.1, LoRA weights scaled by 0.01,
      * one (token, expert) pair per top_k slot, tokens repeat_interleave'd,
      * expert ids uniform in [0, num_experts),
      * topk_weights = softmax over the top_k dim (so they sum to 1 per token),
      * lora_indices per workload.routing: uniform in [0, num_loras) for the
        benchmark-derived configs, or uniform in [-1, num_loras) with the first
        half forced valid for the test-derived ones (-1 means "no LoRA", so the
        pair is skipped).
    The shrink output that feeds the expand kernel is the LoRA-A projection of
    the activations, produced exactly as reference_moe_bgmv_shrink does.
    """
    num_tokens = workload.num_tokens
    hidden_size = workload.hidden_size
    rank = workload.rank
    num_experts = workload.num_experts
    top_k = workload.top_k
    num_loras = workload.num_loras
    num_slices = workload.num_slices
    dtype = workload.dtype
    feat_out = hidden_size
    num_pairs = num_tokens * top_k

    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device) * 0.1

    lora_a_weights = [
        torch.randn(num_loras, num_experts, rank, hidden_size, dtype=dtype, device=device)
        * 0.01
        for _ in range(num_slices)
    ]
    lora_b_weights = [
        torch.randn(num_loras, num_experts, feat_out, rank, dtype=dtype, device=device) * 0.01
        for _ in range(num_slices)
    ]

    sorted_token_ids = torch.arange(
        num_tokens, device=device, dtype=torch.int64
    ).repeat_interleave(top_k)
    expert_ids = torch.randint(
        0, num_experts, (num_pairs,), device=device, dtype=torch.int64
    )
    topk_weights = (
        torch.softmax(torch.randn(num_tokens, top_k, device=device), dim=-1)
        .view(-1)
        .to(torch.float32)
    )
    if workload.routing == "all_valid":
        # benchmarks/bench_bgmv_moe.py: every token has a LoRA adapter.
        lora_indices = torch.randint(
            0, num_loras, (num_tokens,), device=device, dtype=torch.int64
        )
    else:
        # tests/moe/test_bgmv_moe.py: some tokens have no LoRA (-1), with the
        # first half forced valid.
        lora_indices = torch.randint(
            -1, num_loras, (num_tokens,), device=device, dtype=torch.int64
        )
        lora_indices[: num_tokens // 2] = torch.randint(
            0, num_loras, (num_tokens // 2,), device=device, dtype=torch.int64
        )

    # Shrink output (input to the expand projection), built with the same
    # gather-and-matmul the PR's reference shrink performs.
    shrink_out = torch.zeros(num_slices, num_pairs, rank, dtype=dtype, device=device)
    valid_lora = lora_indices[sorted_token_ids]
    valid = valid_lora >= 0
    if bool(valid.any()):
        idx = valid.nonzero(as_tuple=True)[0]
        tok = sorted_token_ids[idx]
        lid = valid_lora[idx]
        eid = expert_ids[idx]
        for s in range(num_slices):
            w_a = lora_a_weights[s][lid, eid]  # [nvalid, rank, hidden]
            shrink_out[s, idx] = torch.einsum("nh,nrh->nr", x[tok], w_a)

    # Column offset of each slice inside the output buffer (host-side setup,
    # done outside the timed region in benchmarks/bench_bgmv_moe.py).
    slice_start_loc = torch.tensor(
        [s * feat_out for s in range(num_slices)], dtype=torch.int64, device=device
    )

    # Per-(slice, expert) LoRA-B pointer table, built the way fill_w_ptr does.
    # bench_bgmv_moe.py builds this once before the timed loop, so it is part of
    # the inputs rather than of either implementation.
    w_ptr = torch.empty(num_slices, num_experts, dtype=torch.int64, device=device)
    lora_stride = 0
    for s in range(num_slices):
        w = lora_b_weights[s]
        expert_stride_bytes = w.stride(1) * w.element_size()
        arange = torch.arange(num_experts, dtype=torch.int64, device=device)
        w_ptr[s, :num_experts] = arange * expert_stride_bytes + w.data_ptr()
        lora_stride = w.stride(0)

    return {
        "shrink_out": shrink_out,
        "lora_b_weights": lora_b_weights,
        "sorted_token_ids": sorted_token_ids,
        "expert_ids": expert_ids,
        "topk_weights": topk_weights,
        "lora_indices": lora_indices,
        "slice_start_loc": slice_start_loc,
        "w_ptr": w_ptr,
        "lora_stride": lora_stride,
        "num_tokens": num_tokens,
    }
