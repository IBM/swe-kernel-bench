# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workload definitions for the RMS norm kernel benchmark."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_size: int
    dtype: torch.dtype


# Shapes from benchmarks/kernels/benchmark_rmsnorm.py: dtype=bfloat16,
# hidden_size = head_num * 128 with head_num in {32, 48}, num_tokens =
# batch_size * seq_len with batch_size in {1, 4, 16, 64} and seq_len a power of
# two in [64, 1024].  Plus shapes from tests/kernels/core/test_layernorm.py:
# num_tokens in {7, 83, 4096}, hidden_size in {768, 769, 5120, 5125, 8192},
# dtype in {half, bfloat16, float}.
FULL_WORKLOADS = [
    # benchmark_rmsnorm.py: head_num=32 -> hidden_size=4096
    Workload("t64_h4096_bf16", num_tokens=64, hidden_size=4096, dtype=torch.bfloat16),
    Workload("t1024_h4096_bf16", num_tokens=1024, hidden_size=4096, dtype=torch.bfloat16),
    Workload("t16384_h4096_bf16", num_tokens=16384, hidden_size=4096, dtype=torch.bfloat16),
    Workload("t65536_h4096_bf16", num_tokens=65536, hidden_size=4096, dtype=torch.bfloat16),
    # benchmark_rmsnorm.py: head_num=48 -> hidden_size=6144
    Workload("t4096_h6144_bf16", num_tokens=4096, hidden_size=6144, dtype=torch.bfloat16),
    Workload("t65536_h6144_bf16", num_tokens=65536, hidden_size=6144, dtype=torch.bfloat16),
    # test_layernorm.py shapes / dtypes, including hidden sizes that are not
    # multiples of 8 (5125 is odd -> vec_size 1, 769 is odd, 5120 is 16-wide)
    Workload("t4096_h8192_fp16", num_tokens=4096, hidden_size=8192, dtype=torch.float16),
    Workload("t4096_h5120_fp32", num_tokens=4096, hidden_size=5120, dtype=torch.float32),
    Workload("t83_h5125_bf16", num_tokens=83, hidden_size=5125, dtype=torch.bfloat16),
    Workload("t4096_h769_bf16", num_tokens=4096, hidden_size=769, dtype=torch.bfloat16),
    Workload("t7_h768_bf16", num_tokens=7, hidden_size=768, dtype=torch.bfloat16),
]

QUICK_WORKLOADS = [
    Workload("t1024_h4096_bf16", num_tokens=1024, hidden_size=4096, dtype=torch.bfloat16),
    Workload("t83_h5125_bf16", num_tokens=83, hidden_size=5125, dtype=torch.bfloat16),
    Workload("t4096_h5120_fp32", num_tokens=4096, hidden_size=5120, dtype=torch.float32),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # tests/kernels/core/test_layernorm.py constructs the input as
    # randn(num_tokens, hidden_size) scaled by 1 / (2 * hidden_size) and the
    # weight as normal_(mean=1.0, std=0.1).
    hidden_size = workload.hidden_size
    scale = 1 / (2 * hidden_size)
    x = torch.randn(
        workload.num_tokens, hidden_size, dtype=workload.dtype, device=device
    )
    x *= scale
    weight = torch.empty(hidden_size, dtype=workload.dtype, device=device)
    weight.normal_(mean=1.0, std=0.1)
    return {"x": x, "weight": weight, "epsilon": 1e-6}
