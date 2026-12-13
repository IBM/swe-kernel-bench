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
    M: int
    N: int
    K: int
    in_dtype: torch.dtype = torch.int8
    out_dtype: torch.dtype = torch.float16
    use_scalar_scale_a: bool = False
    use_scalar_scale_b: bool = False
    use_bias: bool = True


# Shapes/dtypes/flags taken from the pytest parametrization of
# tests/kernels/test_triton_scaled_mm.py:
#   M in {1, 33, 64, 512}, N in {256, 971, 20486}, K in {128, 496, 1024},
#   out_dtype in {float16, bfloat16},
#   in_dtype from get_8bit_types() = {int8} plus {float8_e4m3fn} on CUDA
#   devices with capability >= 89 (float8_e4m3fnuz on ROCm),
#   use_scalar_scale_a / use_scalar_scale_b / use_bias in {True, False}.
FULL_WORKLOADS = [
    Workload("M1_N256_K128_fp16_pertok_perchan_bias", M=1, N=256, K=128),
    Workload("M33_N971_K496_fp16_pertok_perchan_bias", M=33, N=971, K=496),
    Workload("M64_N256_K1024_bf16_pertok_perchan_bias",
             M=64,
             N=256,
             K=1024,
             out_dtype=torch.bfloat16),
    Workload("M512_N256_K1024_fp16_scalar_scales_nobias",
             M=512,
             N=256,
             K=1024,
             use_scalar_scale_a=True,
             use_scalar_scale_b=True,
             use_bias=False),
    Workload("M512_N971_K496_bf16_pertok_perchan_nobias",
             M=512,
             N=971,
             K=496,
             out_dtype=torch.bfloat16,
             use_bias=False),
    Workload("M512_N20486_K1024_fp16_pertok_perchan_bias",
             M=512,
             N=20486,
             K=1024),
    # fp8 input dtype (torch.float8_e4m3fn on CUDA), included by
    # get_8bit_types() whenever the device supports capability 89.
    Workload("M33_N971_K496_fp8_fp16_pertok_perchan_bias",
             M=33,
             N=971,
             K=496,
             in_dtype=torch.float8_e4m3fn),
    Workload("M512_N971_K1024_fp8_bf16_pertok_perchan_nobias",
             M=512,
             N=971,
             K=1024,
             in_dtype=torch.float8_e4m3fn,
             out_dtype=torch.bfloat16,
             use_bias=False),
    Workload("M512_N20486_K1024_fp8_fp16_scalar_scales_bias",
             M=512,
             N=20486,
             K=1024,
             in_dtype=torch.float8_e4m3fn,
             use_scalar_scale_a=True,
             use_scalar_scale_b=True),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[1],
    FULL_WORKLOADS[3],
    FULL_WORKLOADS[6],
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    M, N, K = workload.M, workload.N, workload.K
    in_dtype = workload.in_dtype
    out_dtype = workload.out_dtype

    # NOTE: values are kept small enough that the float16/bfloat16 output
    # cannot overflow to inf (see the comment in the PR's test).
    if torch.tensor([1, 1], dtype=in_dtype).is_floating_point():
        a = (0.25 * torch.rand((M, K), dtype=torch.float32,
                               device=device)).to(in_dtype)
        b = (0.25 * torch.rand((K, N), dtype=torch.float32,
                               device=device)).to(in_dtype)
    else:
        a = torch.randint(-32, 32, (M, K), dtype=in_dtype, device=device)
        b = torch.randint(-32, 32, (K, N), dtype=in_dtype, device=device)

    if workload.use_scalar_scale_a:
        scale_a = torch.rand((1, 1), device=device)
    else:
        scale_a = 0.25 * torch.rand((M, 1), device=device)

    if workload.use_scalar_scale_b:
        scale_b = torch.rand((1, 1), device=device)
    else:
        scale_b = 0.25 * torch.rand((N, 1), device=device)

    bias = None
    if workload.use_bias:
        bias = torch.rand((N, ), device=device, dtype=out_dtype)

    return {
        "a": a,
        "b": b,
        "scale_a": scale_a,
        "scale_b": scale_b,
        "out_dtype": out_dtype,
        "bias": bias,
    }
