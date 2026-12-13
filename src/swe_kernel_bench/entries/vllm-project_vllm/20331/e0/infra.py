# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for dynamic per-token int8 quantization kernels.

Shapes and dtypes follow tests/kernels/quantization/test_int8_quant.py:
    DTYPES = [torch.half, torch.bfloat16, torch.float]
    HIDDEN_SIZES = [16, 67, 768, 5137, 8193] + list(range(1024, 1033))
    NUM_TOKENS = [1, 7, 83, 4096]
and the PR's throughput benchmark (Llama-3.1-8B w8a8: hidden_size 4096,
input-len 1000 -> a few thousand tokens per forward).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_size: int
    dtype: str
    symmetric: bool


_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _wl(num_tokens, hidden_size, dtype, symmetric):
    tag = "sym" if symmetric else "azp"
    return Workload(
        name=f"t{num_tokens}_h{hidden_size}_{dtype}_{tag}",
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        dtype=dtype,
        symmetric=symmetric,
    )


FULL_WORKLOADS = [
    # Llama-3.1-8B-w8a8 hidden size (the PR's throughput benchmark model),
    # aligned so the vectorized fast path applies.
    _wl(4096, 4096, "float16", True),
    _wl(4096, 4096, "bfloat16", True),
    _wl(4096, 4096, "float16", False),
    _wl(4096, 4096, "bfloat16", False),
    # Test-suite hidden sizes: aligned, and misaligned/tail cases.
    _wl(4096, 8193, "float16", True),
    _wl(4096, 8193, "float16", False),
    _wl(4096, 5137, "bfloat16", True),
    _wl(4096, 768, "float16", True),
    _wl(4096, 1024, "float32", True),
    _wl(4096, 1031, "float16", True),
    _wl(4096, 1031, "float16", False),
    _wl(83, 67, "float16", True),
    _wl(83, 67, "float16", False),
    _wl(83, 16, "bfloat16", True),
    _wl(7, 5137, "float32", False),
    _wl(1, 8193, "float16", True),
]

QUICK_WORKLOADS = [
    _wl(4096, 4096, "float16", True),
    _wl(4096, 4096, "bfloat16", False),
    _wl(4096, 1031, "float16", True),
    _wl(83, 67, "float16", False),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = _DTYPES[workload.dtype]
    # Mirrors the test construction exactly:
    #   symmetric : torch.rand(...) * 1000
    #   asymmetric: torch.rand(...) * 1000 - 300  (spans zero, so (max - min)
    #               is non-degenerate for the azp scale)
    x = torch.rand(
        workload.num_tokens, workload.hidden_size, dtype=dtype, device=device
    ) * 1000
    if not workload.symmetric:
        x = x - 300
    return {"input": x, "symmetric": workload.symmetric}
