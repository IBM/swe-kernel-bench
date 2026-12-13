# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the AWQ 4-bit linear layer (vllm PR #2566).

Shapes come from the model the PR benchmarks (TheBloke/Mistral-7B-Instruct-v0.2-AWQ,
hidden_size=4096, intermediate_size=14336, AWQ group_size=128) and from the token
counts in the PR's throughput table (input lengths 256 / 512 / 1024 / 4096 / 16384,
threshold 256).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int      # M: number of tokens (rows of the activation matrix)
    in_features: int     # IC
    out_features: int    # OC
    group_size: int = 128


# Mistral-7B AWQ linear layers:
#   qkv_proj   : 4096 -> 6144   (32 q heads + 8 kv heads of 128, fused)
#   o_proj     : 4096 -> 4096
#   gate_up_proj: 4096 -> 28672 (2 x 14336, fused)
#   down_proj  : 14336 -> 4096
FULL_WORKLOADS = [
    Workload("t256_qkv_4096x6144", num_tokens=256, in_features=4096, out_features=6144),
    Workload("t256_down_14336x4096", num_tokens=256, in_features=14336, out_features=4096),
    Workload("t512_o_4096x4096", num_tokens=512, in_features=4096, out_features=4096),
    Workload("t1024_gateup_4096x28672", num_tokens=1024, in_features=4096, out_features=28672),
    Workload("t1024_down_14336x4096", num_tokens=1024, in_features=14336, out_features=4096),
    Workload("t4096_qkv_4096x6144", num_tokens=4096, in_features=4096, out_features=6144),
    Workload("t16384_o_4096x4096", num_tokens=16384, in_features=4096, out_features=4096),
]

QUICK_WORKLOADS = [
    Workload("t256_qkv_4096x6144", num_tokens=256, in_features=4096, out_features=6144),
    Workload("t1024_down_14336x4096", num_tokens=1024, in_features=14336, out_features=4096),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    """Build an AWQ-quantized linear layer's weights plus an FP16 activation batch.

    Layout matches ``AWQLinearMethod.create_weights``:
      qweight: [IC, OC // 8]        int32, 8 x 4-bit values packed per int32
      qzeros : [IC // G, OC // 8]   int32, same packing
      scales : [IC // G, OC]        float16
    The 4-bit values are unsigned in [0, 15]; scales are small positive numbers so
    that the dequantized weights stay in the range a real AWQ checkpoint produces.
    """
    M = workload.num_tokens
    IC = workload.in_features
    OC = workload.out_features
    G = workload.group_size
    pack_factor = 8

    x = torch.randn(M, IC, device=device, dtype=torch.half) / (IC ** 0.5)

    # 4-bit weight nibbles, packed 8-per-int32 in the AWQ order.
    q = torch.randint(0, 16, (IC, OC), device=device, dtype=torch.int32)
    z = torch.randint(0, 16, (IC // G, OC), device=device, dtype=torch.int32)

    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28],
                          device=device, dtype=torch.int32)
    qweight = (q.reshape(IC, OC // pack_factor, pack_factor) << shifts).sum(-1).to(torch.int32)
    qzeros = (z.reshape(IC // G, OC // pack_factor, pack_factor) << shifts).sum(-1).to(torch.int32)

    scales = (torch.rand(IC // G, OC, device=device, dtype=torch.half) * 0.02 + 0.002)

    return {
        "x": x,
        "qweight": qweight,
        "qzeros": qzeros,
        "scales": scales,
        "pack_factor": pack_factor,
    }
