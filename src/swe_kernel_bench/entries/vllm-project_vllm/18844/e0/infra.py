# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the fp8 quantization kernels (static/dynamic per-tensor, dynamic per-token)."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_size: int
    dtype: torch.dtype
    # "static"             -> torch.ops._C.static_scaled_fp8_quant
    # "dynamic_per_tensor" -> torch.ops._C.dynamic_scaled_fp8_quant
    # "dynamic_per_token"  -> torch.ops._C.dynamic_per_token_scaled_fp8_quant
    mode: str
    # Whether the dynamic per-token mode is given a scale upper bound
    # (SCALE_UBS = [True, False] in the PR's test file).
    scale_ub: bool = False


# The kernel-sweep figures in the PR description sweep the number of tokens at
# hidden_size = 4096 for both the static per-tensor and the dynamic per-token
# paths ("kernel speedup of up to 40% once processing > 512 tokens at
# hidden_size=4k", "up to 99% once processing > 2k tokens at hidden_size=4k"),
# and the e2e runs quantize Llama-3.1-8B activations (hidden_size 4096).
# benchmarks/kernels/benchmark_quant.py defaults to
# --num-tokens 4096 --hidden-size 8192 --dtype half.
# The remaining rows are tuples of the Cartesian product parametrized by
# tests/kernels/quantization/test_fp8_quant.py:
#   NUM_TOKENS   = [1, 7, 83, 4096]
#   HIDDEN_SIZES = [1, 2, 3, 4, 16, 67, 768, 2048, 5120, 5137, 8192, 8193]
#                  + list(range(1024, 1033))
#   DTYPES       = [torch.half, torch.bfloat16, torch.float]
# and include hidden sizes that are not multiples of 16 (67, 5137, 8193, 1028)
# so the scalar fallback path is exercised too.
FULL_WORKLOADS = [
    # --- PR description sweep: hidden_size = 4096, token sweep ---
    Workload("static_t512_h4096_bf16", num_tokens=512, hidden_size=4096,
             dtype=torch.bfloat16, mode="static"),
    Workload("static_t2048_h4096_bf16", num_tokens=2048, hidden_size=4096,
             dtype=torch.bfloat16, mode="static"),
    Workload("static_t4096_h4096_bf16", num_tokens=4096, hidden_size=4096,
             dtype=torch.bfloat16, mode="static"),
    Workload("pertoken_t512_h4096_bf16", num_tokens=512, hidden_size=4096,
             dtype=torch.bfloat16, mode="dynamic_per_token"),
    Workload("pertoken_t2048_h4096_bf16", num_tokens=2048, hidden_size=4096,
             dtype=torch.bfloat16, mode="dynamic_per_token"),
    Workload("pertoken_t4096_h4096_bf16", num_tokens=4096, hidden_size=4096,
             dtype=torch.bfloat16, mode="dynamic_per_token"),
    # --- benchmarks/kernels/benchmark_quant.py defaults ---
    Workload("pertensor_t4096_h8192_fp16", num_tokens=4096, hidden_size=8192,
             dtype=torch.float16, mode="dynamic_per_tensor"),
    Workload("static_t4096_h8192_fp16", num_tokens=4096, hidden_size=8192,
             dtype=torch.float16, mode="static"),
    # --- test_fp8_quant.py configurations ---
    Workload("pertoken_t4096_h5120_fp16_ub", num_tokens=4096,
             hidden_size=5120, dtype=torch.float16,
             mode="dynamic_per_token", scale_ub=True),
    Workload("pertoken_t83_h1024_fp32", num_tokens=83, hidden_size=1024,
             dtype=torch.float32, mode="dynamic_per_token"),
    Workload("pertoken_t4096_h5137_bf16", num_tokens=4096, hidden_size=5137,
             dtype=torch.bfloat16, mode="dynamic_per_token"),
    Workload("pertoken_t7_h67_fp16", num_tokens=7, hidden_size=67,
             dtype=torch.float16, mode="dynamic_per_token"),
    Workload("pertensor_t4096_h8193_bf16", num_tokens=4096,
             hidden_size=8193, dtype=torch.bfloat16,
             mode="dynamic_per_tensor"),
    Workload("pertensor_t83_h1028_fp16", num_tokens=83, hidden_size=1028,
             dtype=torch.float16, mode="dynamic_per_tensor"),
    Workload("static_t1_h2048_fp16", num_tokens=1, hidden_size=2048,
             dtype=torch.float16, mode="static"),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[2],   # static_t4096_h4096_bf16
    FULL_WORKLOADS[5],   # pertoken_t4096_h4096_bf16
    FULL_WORKLOADS[6],   # pertensor_t4096_h8192_fp16
    FULL_WORKLOADS[10],  # pertoken_t4096_h5137_bf16
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # tests/kernels/quantization/test_fp8_quant.py builds its activations with
    #   x = torch.rand(num_tokens, hidden_size, dtype=dtype, device="cuda")
    # (plus 1e-6 in the per-token test to avoid nans), and derives the optional
    # upper bound as scale_ub = torch.mean(x).to(torch.float32).
    x = torch.rand(
        workload.num_tokens, workload.hidden_size,
        dtype=workload.dtype, device=device,
    )
    if workload.mode == "dynamic_per_token":
        x = x + 1e-6

    scale = None
    if workload.mode == "static":
        # ops.scaled_fp8_quant takes a single-element per-tensor scale; the
        # static test passes the scale produced by the reference per-tensor
        # quantization, i.e. amax / float8_e4m3.max.
        scale = (
            x.abs().max().to(dtype=torch.float32)
            / torch.finfo(torch.float8_e4m3fn).max
        ).reshape(1)

    scale_ub = None
    if workload.scale_ub:
        scale_ub = torch.mean(x).to(dtype=torch.float32, device=device)

    return {
        "input": x,
        "mode": workload.mode,
        "scale": scale,
        "scale_ub": scale_ub,
    }
