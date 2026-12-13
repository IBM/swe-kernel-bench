# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    m: int          # number of tokens
    e: int          # number of experts
    topk: int       # experts per token
    renormalize: bool = False


# Shapes follow the (m, e, topk) grids that exercise the TRT-LLM MoE routing paths
# this packing feeds: tests/kernels/moe/test_flashinfer_moe.py (m from MNK_FACTORS,
# i.e. 2, 64, 224; e in {40, 64, 256}, topk in {1, 6, 8}) and
# tests/kernels/moe/test_flashinfer.py (m in {1, 10, 127, 256}, e = 16, topk = 1).
# Both test families route with renormalize=False.
FULL_WORKLOADS = [
    Workload("m1_e16_topk1", m=1, e=16, topk=1),
    Workload("m10_e16_topk1", m=10, e=16, topk=1),
    Workload("m127_e16_topk1", m=127, e=16, topk=1),
    Workload("m256_e16_topk1", m=256, e=16, topk=1),
    Workload("m2_e40_topk1", m=2, e=40, topk=1),
    Workload("m64_e64_topk6", m=64, e=64, topk=6),
    Workload("m224_e256_topk8", m=224, e=256, topk=8),
]

QUICK_WORKLOADS = [
    Workload("m10_e16_topk1", m=10, e=16, topk=1),
    Workload("m224_e256_topk8", m=224, e=256, topk=8),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Mirrors fused_topk(): softmax over random bf16 router logits, then top-k, with
    # renormalize=False as both cited test families request.
    # topk_weights are float32 and non-negative; topk_ids are int32 expert indices.
    score = torch.randn((workload.m, workload.e), device=device, dtype=torch.bfloat16)
    probs = torch.softmax(score.float(), dim=-1)
    topk_weights, topk_ids = torch.topk(probs, workload.topk, dim=-1)
    if workload.renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights.to(torch.float32).contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    return {"topk_ids": topk_ids, "topk_weights": topk_weights}
