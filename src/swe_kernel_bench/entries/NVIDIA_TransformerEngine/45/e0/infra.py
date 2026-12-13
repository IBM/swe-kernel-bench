# Upstream legal notices.
# Copyright (c) 2022-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workloads for the RMSNorm forward benchmark.

Shapes come from the (N, H) test_cases table in tests/cpp/operator/test_rmsnorm.cu
added by the PR, plus the tuned hidden sizes named in the PR description
(H = 512, 768, 1024, 2048, 4096 for the t5x model). The dtype combinations are
the ones that test's INSTANTIATE_TEST_SUITE_P sweeps and does not skip: input
in {fp32, bf16, fp16} crossed with output in {fp32, bf16, fp16, fp8e4m3},
skipping sizeof(input) < sizeof(output) and fp16/bf16 mixes.

Input construction mirrors the test, which fills `input` and `gamma` with
fillUniform (uniform values in [-2, 1)), picks the fp8 output scale with
setRandomScale (also uniform in [-2, 1)) and uses epsilon = 1e-5.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    N: int
    H: int
    dtype: str
    out_dtype: str


# (N, H) pairs from test_rmsnorm.cu `test_cases`. The first five hit the tuned
# kernel (H registered as tuned and N % 4 == 0); the prime-sized ones fall
# through to the general kernel.
FULL_WORKLOADS = [
    # same-dtype output
    Workload("bf16_N2048_H4096", N=2048, H=4096, dtype="bfloat16", out_dtype="bfloat16"),
    Workload("bf16_N768_H2048", N=768, H=2048, dtype="bfloat16", out_dtype="bfloat16"),
    Workload("bf16_N256_H1024", N=256, H=1024, dtype="bfloat16", out_dtype="bfloat16"),
    Workload("bf16_N128_H768", N=128, H=768, dtype="bfloat16", out_dtype="bfloat16"),
    Workload("bf16_N64_H512", N=64, H=512, dtype="bfloat16", out_dtype="bfloat16"),
    Workload("bf16_N173_H409", N=173, H=409, dtype="bfloat16", out_dtype="bfloat16"),
    Workload("bf16_N71_H3571", N=71, H=3571, dtype="bfloat16", out_dtype="bfloat16"),
    Workload("bf16_N29_H17389", N=29, H=17389, dtype="bfloat16", out_dtype="bfloat16"),
    Workload("fp16_N2048_H4096", N=2048, H=4096, dtype="float16", out_dtype="float16"),
    Workload("fp16_N256_H1024", N=256, H=1024, dtype="float16", out_dtype="float16"),
    Workload("fp32_N2048_H4096", N=2048, H=4096, dtype="float32", out_dtype="float32"),
    Workload("fp32_N256_H1024", N=256, H=1024, dtype="float32", out_dtype="float32"),
    Workload("fp32_N64_H512", N=64, H=512, dtype="float32", out_dtype="float32"),
    Workload("fp32_N173_H409", N=173, H=409, dtype="float32", out_dtype="float32"),
    # fp32 input, narrower float output (general-kernel registrations)
    Workload("fp32in_bf16out_N173_H409", N=173, H=409, dtype="float32", out_dtype="bfloat16"),
    Workload("fp32in_fp16out_N71_H3571", N=71, H=3571, dtype="float32", out_dtype="float16"),
    # fp8 output (amax / scale / scale_inv path)
    Workload("bf16in_fp8out_N2048_H4096", N=2048, H=4096, dtype="bfloat16", out_dtype="float8_e4m3"),
    Workload("bf16in_fp8out_N256_H1024", N=256, H=1024, dtype="bfloat16", out_dtype="float8_e4m3"),
    Workload("fp16in_fp8out_N256_H1024", N=256, H=1024, dtype="float16", out_dtype="float8_e4m3"),
    Workload("fp32in_fp8out_N256_H1024", N=256, H=1024, dtype="float32", out_dtype="float8_e4m3"),
    Workload("bf16in_fp8out_N173_H409", N=173, H=409, dtype="bfloat16", out_dtype="float8_e4m3"),
    Workload("bf16in_fp8out_N29_H17389", N=29, H=17389, dtype="bfloat16", out_dtype="float8_e4m3"),
]

QUICK_WORKLOADS = [
    Workload("bf16_N256_H1024", N=256, H=1024, dtype="bfloat16", out_dtype="bfloat16"),
    Workload("bf16_N173_H409", N=173, H=409, dtype="bfloat16", out_dtype="bfloat16"),
    Workload("fp32_N64_H512", N=64, H=512, dtype="float32", out_dtype="float32"),
    Workload("fp32in_bf16out_N173_H409", N=173, H=409, dtype="float32", out_dtype="bfloat16"),
    Workload("bf16in_fp8out_N256_H1024", N=256, H=1024, dtype="bfloat16", out_dtype="float8_e4m3"),
]

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = _DTYPES[workload.dtype]
    # test_common.cu fillUniform: uniform_real_distribution(-2, 1)
    x = (torch.rand(workload.N, workload.H, device=device, dtype=torch.float32) * 3.0 - 2.0).to(
        dtype
    )
    gamma = (torch.rand(workload.H, device=device, dtype=torch.float32) * 3.0 - 2.0).to(dtype)
    # test_common.cu setRandomScale: uniform_real_distribution(-2, 1). Only read
    # by the kernel when the output type is fp8.
    scale = torch.rand(1, device=device, dtype=torch.float32) * 3.0 - 2.0
    return {
        "x": x,
        "gamma": gamma,
        "eps": 1e-5,
        "out_dtype": workload.out_dtype,
        "scale": scale,
    }
