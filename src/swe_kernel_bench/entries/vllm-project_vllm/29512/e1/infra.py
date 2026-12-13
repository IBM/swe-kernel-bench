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
    num_tokens: int
    d: int
    dtype: torch.dtype
    alpha: float
    limit: float


_DTYPE_TAG = {torch.half: "fp16", torch.bfloat16: "bf16", torch.float: "fp32"}


def _wl(num_tokens: int, d: int, dtype: torch.dtype) -> Workload:
    return Workload(
        name=f"tokens{num_tokens}_d{d}_{_DTYPE_TAG[dtype]}",
        num_tokens=num_tokens,
        d=d,
        dtype=dtype,
        # SwigluOAIAndMul defaults (gpt-oss): alpha=1.702, limit=7.0
        alpha=1.702,
        limit=7.0,
    )


# Shapes from tests/kernels/core/test_activation.py::test_act_and_mul
# (NUM_TOKENS = [7, 83, 2048], D = [512, 13824], DTYPES = half/bfloat16/float),
# plus the microbenchmark sweep of benchmarks/kernels/benchmark_activation.py
# (num_tokens = batch_size * seq_len, intermediate_size in [3072, 9728, 12288],
#  where the op's d is intermediate_size // 2).
FULL_WORKLOADS = [
    _wl(num_tokens, d, dtype)
    for dtype in (torch.half, torch.bfloat16, torch.float)
    for num_tokens in (7, 83, 2048)
    for d in (512, 13824)
] + [
    _wl(num_tokens, d, torch.bfloat16)
    for num_tokens in (16, 1024, 16 * 1024)
    for d in (1536, 4864, 6144)
]

QUICK_WORKLOADS = [
    _wl(7, 512, torch.half),
    _wl(2048, 13824, torch.bfloat16),
    _wl(16 * 1024, 6144, torch.bfloat16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Matches the test / benchmark construction: plain randn over [..., 2 * d].
    x = torch.randn(
        workload.num_tokens, 2 * workload.d, dtype=workload.dtype, device=device
    )
    return {"x": x, "alpha": workload.alpha, "limit": workload.limit}
