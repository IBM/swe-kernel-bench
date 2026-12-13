# Upstream legal notices.
# Copyright (c) 2022-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workloads for QKV preparation for FlashAttention.

The inputs are the three q/k/v views that `MultiHeadAttention.forward` hands to
`FlashAttention.forward`: the output of the fused QKV GEMM is a single
contiguous [s, b, n, 3*h] buffer whose last dimension holds the q/k/v head
channels interleaved per head, and it is split along that last dimension into
three non-contiguous [s, b, n, h] views (`torch.split`, no copy) that all alias
the same storage.  The consumer needs three separate contiguous [b, s, n, h]
tensors.

Shapes and dtypes follow the GPT-scale configuration used in the repository's own
documentation example (hidden_size=4096, num_attention_heads=32 -> h=128,
sequence_length=2048, batch_size=4, dtype fp16/bf16), which is the
configuration that satisfies the dispatch guard of the fused path
(h == 128 and s * b >= 512).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    s: int          # sequence length
    b: int          # batch size
    n: int          # attention heads
    h: int          # head dim (kernel requires 128)
    dtype: torch.dtype = torch.float16


FULL_WORKLOADS = [
    # hidden_size 4096 / 32 heads -> h = 128, sequence_length 2048, batch_size 4:
    # the GPT layer configuration from docs/examples.  Both dtypes FlashAttention
    # (and the kernel's Half/BFloat16 dispatch) support are covered.
    Workload("s2048_b4_n32_h128_fp16", s=2048, b=4, n=32, h=128, dtype=torch.float16),
    Workload("s2048_b4_n32_h128_bf16", s=2048, b=4, n=32, h=128, dtype=torch.bfloat16),
]

QUICK_WORKLOADS = [
    Workload("s2048_b4_n32_h128_fp16", s=2048, b=4, n=32, h=128, dtype=torch.float16),
    Workload("s2048_b4_n32_h128_bf16", s=2048, b=4, n=32, h=128, dtype=torch.bfloat16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Activations coming out of the fused QKV GEMM: a single contiguous
    # [s, b, n, 3 * h] buffer holding q, k and v interleaved on the last dim.
    mixed_x_layer = torch.randn(
        workload.s, workload.b, workload.n, 3 * workload.h,
        device=device, dtype=workload.dtype,
    )

    # mixed_x_layer --> 3 [s, b, n, h] non-contiguous views onto one storage.
    query_layer, key_layer, value_layer = torch.split(
        mixed_x_layer, workload.h, dim=-1
    )

    return {
        "query_layer": query_layer,
        "key_layer": key_layer,
        "value_layer": value_layer,
    }
