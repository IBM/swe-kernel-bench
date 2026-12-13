# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the fused SiLU+Mul + per-(token, group) block quant kernel.

Shapes/dtypes come from PR 44173:
  * performance sweep (PR description): H200, hidden_size = 2048, group_size = 128,
    BF16 input, M = num_tokens * top_k in {512, 4096, 16384, 65536}
  * bitwise-equivalence dump (PR description): M in {16, 64, 128, 256, 512, 1024,
    4096, 16384, 65536} for both FP8 and INT8
  * dtype / group_size / hidden_size coverage from the existing unit test
    tests/kernels/core/test_fused_silu_mul_block_quant.py
    (DTYPES = [float16, bfloat16], QUANT_DTYPES = [fp8, int8],
     GROUP_SIZES = [64, 128], hidden sizes 64 / 2048 / 5120,
     num_tokens 1 / 16 / 128 / 512, x = randn(...) * (1 / hidden_size))
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_size: int
    group_size: int
    dtype: torch.dtype
    quant_dtype: torch.dtype
    is_scale_transposed: bool = False


FULL_WORKLOADS = [
    # PR performance sweep: hidden_size 2048, group_size 128, BF16, FP8 out.
    Workload("M512_h2048_g128_bf16_fp8", 512, 2048, 128, torch.bfloat16,
             torch.float8_e4m3fn),
    Workload("M4096_h2048_g128_bf16_fp8", 4096, 2048, 128, torch.bfloat16,
             torch.float8_e4m3fn),
    Workload("M16384_h2048_g128_bf16_fp8", 16384, 2048, 128, torch.bfloat16,
             torch.float8_e4m3fn),
    Workload("M65536_h2048_g128_bf16_fp8", 65536, 2048, 128, torch.bfloat16,
             torch.float8_e4m3fn),
    # INT8 output (bitwise-equivalence dump covers FP8 and INT8).
    Workload("M4096_h2048_g128_bf16_int8", 4096, 2048, 128, torch.bfloat16,
             torch.int8),
    Workload("M16384_h2048_g128_bf16_int8", 16384, 2048, 128, torch.bfloat16,
             torch.int8),
    # Small-M decode shapes from the equivalence dump.
    Workload("M16_h2048_g128_bf16_fp8", 16, 2048, 128, torch.bfloat16,
             torch.float8_e4m3fn),
    Workload("M128_h2048_g128_bf16_fp8", 128, 2048, 128, torch.bfloat16,
             torch.float8_e4m3fn),
    # group_size 64 (EPT 2) and FP16 input, from the unit-test parametrization.
    Workload("M4096_h2048_g64_bf16_fp8", 4096, 2048, 64, torch.bfloat16,
             torch.float8_e4m3fn),
    Workload("M4096_h5120_g128_fp16_fp8", 4096, 5120, 128, torch.float16,
             torch.float8_e4m3fn),
    Workload("M512_h5120_g128_fp16_int8", 512, 5120, 128, torch.float16,
             torch.int8),
    # Transposed scale layout (unit test IS_SCALE_TRANSPOSED = [False, True]).
    Workload("M4096_h2048_g128_bf16_fp8_tscale", 4096, 2048, 128,
             torch.bfloat16, torch.float8_e4m3fn, is_scale_transposed=True),
]

QUICK_WORKLOADS = [
    Workload("M512_h2048_g128_bf16_fp8", 512, 2048, 128, torch.bfloat16,
             torch.float8_e4m3fn),
    Workload("M4096_h2048_g128_bf16_int8", 4096, 2048, 128, torch.bfloat16,
             torch.int8),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # The unit test builds the fused input as
    #   scale = 1 / hidden_size
    #   x = torch.randn(num_tokens, hidden_size * 2, dtype=dtype) * scale
    # i.e. [gate || up] concatenated along the last dim.
    scale = 1.0 / workload.hidden_size
    x = (
        torch.randn(
            workload.num_tokens,
            workload.hidden_size * 2,
            dtype=workload.dtype,
            device=device,
        )
        * scale
    )
    return {
        "x": x,
        "group_size": workload.group_size,
        "quant_dtype": workload.quant_dtype,
        "is_scale_transposed": workload.is_scale_transposed,
    }
