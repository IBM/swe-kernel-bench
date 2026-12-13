# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the RMS norm variance-read benchmark.

Shapes come from the benchmark table in vllm-project/vllm PR #26234
(tokens x hidden_size x dtype sweep over hidden in {1024, 8192}) and from
tests/kernels/core/test_layernorm.py (non-power-of-two hidden sizes such as
769 / 5125 that exercise the unaligned prefix + scalar tail paths).

The tensor construction mirrors benchmarks/kernels/benchmark_layernorm.py and
tests/kernels/core/test_layernorm.py: the input is ``randn`` scaled by
``1 / (2 * hidden_size)`` and the weight is drawn from ``normal(mean=1, std=0.1)``.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_size: int
    dtype: str


_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


FULL_WORKLOADS = [
    # Benchmark-table rows from the PR description (hidden in {1024, 8192}).
    Workload("t2_h8192_fp16", num_tokens=2, hidden_size=8192, dtype="float16"),
    Workload("t128_h1024_bf16", num_tokens=128, hidden_size=1024, dtype="bfloat16"),
    Workload("t1024_h8192_fp16", num_tokens=1024, hidden_size=8192, dtype="float16"),
    Workload("t2048_h8192_bf16", num_tokens=2048, hidden_size=8192, dtype="bfloat16"),
    Workload("t4096_h8192_fp16", num_tokens=4096, hidden_size=8192, dtype="float16"),
    Workload("t8192_h8192_bf16", num_tokens=8192, hidden_size=8192, dtype="bfloat16"),
    Workload("t16384_h8192_fp16", num_tokens=16384, hidden_size=8192, dtype="float16"),
    Workload("t16384_h1024_bf16", num_tokens=16384, hidden_size=1024, dtype="bfloat16"),
    # Test-suite shapes: hidden sizes that are not multiples of VEC_SIZE=8.
    Workload("t4096_h5120_fp16", num_tokens=4096, hidden_size=5120, dtype="float16"),
    Workload("t4096_h5125_fp16", num_tokens=4096, hidden_size=5125, dtype="float16"),
    Workload("t83_h769_bf16", num_tokens=83, hidden_size=769, dtype="bfloat16"),
    Workload("t7_h8_fp32", num_tokens=7, hidden_size=8, dtype="float32"),
]


QUICK_WORKLOADS = [
    Workload("t1024_h8192_fp16", num_tokens=1024, hidden_size=8192, dtype="float16"),
    Workload("t4096_h5125_fp16", num_tokens=4096, hidden_size=5125, dtype="float16"),
    Workload("t83_h769_bf16", num_tokens=83, hidden_size=769, dtype="bfloat16"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = _DTYPES[workload.dtype]
    hidden_size = workload.hidden_size

    scale = 1 / (2 * hidden_size)
    x = torch.randn(workload.num_tokens, hidden_size, dtype=dtype, device=device)
    x *= scale

    weight = torch.empty(hidden_size, dtype=dtype, device=device)
    weight.normal_(mean=1.0, std=0.1)

    return {"x": x, "weight": weight, "eps": 1e-6}
