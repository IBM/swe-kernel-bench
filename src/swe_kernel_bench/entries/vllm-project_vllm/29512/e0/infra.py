# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workload definitions for the gated activation (act_and_mul) kernel."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    d: int
    dtype: torch.dtype = torch.bfloat16


# Shapes follow benchmarks/kernels/benchmark_activation.py, which sweeps
#   batch_size_range = [1, 16, 128]
#   seq_len_range    = [1, 16, 64, 1024, 4096]
#   intermediate_size = [3072, 9728, 12288]
# building x = torch.randn(batch_size * seq_len, intermediate_size).  The layer
# is SiluAndMul, i.e. d = x.shape[-1] // 2, so d = intermediate_size // 2:
#   3072 -> 1536, 9728 -> 4864, 12288 -> 6144.
# Default benchmark dtype is bfloat16.
FULL_WORKLOADS = [
    # batch_size=1, seq_len=1
    Workload("tok1_d1536_bf16", num_tokens=1, d=1536),
    Workload("tok1_d6144_bf16", num_tokens=1, d=6144),
    # batch_size=1, seq_len=1024
    Workload("tok1024_d1536_bf16", num_tokens=1024, d=1536),
    Workload("tok1024_d6144_bf16", num_tokens=1024, d=6144),
    # batch_size=16, seq_len=64 -> 1024 tokens, intermediate_size=9728
    Workload("tok1024_d4864_bf16", num_tokens=1024, d=4864),
    # batch_size=128, seq_len=16 -> 2048 tokens
    Workload("tok2048_d1536_bf16", num_tokens=2048, d=1536),
    Workload("tok2048_d6144_bf16", num_tokens=2048, d=6144),
    # batch_size=1, seq_len=4096
    Workload("tok4096_d6144_bf16", num_tokens=4096, d=6144),
    # batch_size=16, seq_len=4096 -> 65536 tokens (largest bf16 sweep row)
    Workload("tok65536_d1536_bf16", num_tokens=65536, d=1536),
    # tests/kernels/core/test_activation.py: NUM_TOKENS=[7, 83, 2048],
    # D=[512, 13824], DTYPES=[half, bfloat16, float]
    Workload("tok2048_d13824_bf16", num_tokens=2048, d=13824),
    Workload("tok83_d13824_fp16", num_tokens=83, d=13824, dtype=torch.float16),
    Workload("tok2048_d512_fp32", num_tokens=2048, d=512, dtype=torch.float32),
    Workload("tok7_d512_fp16", num_tokens=7, d=512, dtype=torch.float16),
]

QUICK_WORKLOADS = [
    Workload("tok1024_d1536_bf16", num_tokens=1024, d=1536),
    Workload("tok2048_d6144_bf16", num_tokens=2048, d=6144),
    Workload("tok83_d13824_fp16", num_tokens=83, d=13824, dtype=torch.float16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # benchmark_activation.py and test_activation.py both build the fused
    # gate+up tensor as a plain standard-normal draw whose last dim is 2 * d.
    x = torch.randn(
        workload.num_tokens, 2 * workload.d, dtype=workload.dtype, device=device
    )
    out = torch.empty(
        workload.num_tokens, workload.d, dtype=workload.dtype, device=device
    )
    return {"out": out, "input": x}
