# Upstream legal notices.
# Copyright (c) 2022-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workload definitions for the RMSNorm backward benchmark."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    N: int          # rows (batch * seqlen)
    H: int          # hidden size
    dtype: str      # "fp32" | "fp16" | "bf16"


_DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


# Shapes are the test_cases table of tests/cpp/operator/test_rmsnorm.cu:
#   {2048, 4096}, {768, 2048}, {256, 1024}, {128, 768}, {64, 512},
#   {173, 409}, {71, 3571}, {29, 17389}
# The first five hit hidden sizes that have a tuned launcher registered
# (512/768/1024/2048/4096 with rows % 4 == 0); the prime-sized ones fall
# through to the general launcher. dtypes are the input types the suite
# instantiates (fp32, bf16, fp16).
FULL_WORKLOADS = [
    Workload("N2048_H4096_fp32", N=2048, H=4096, dtype="fp32"),
    Workload("N2048_H4096_bf16", N=2048, H=4096, dtype="bf16"),
    Workload("N2048_H4096_fp16", N=2048, H=4096, dtype="fp16"),
    Workload("N768_H2048_bf16", N=768, H=2048, dtype="bf16"),
    Workload("N256_H1024_bf16", N=256, H=1024, dtype="bf16"),
    Workload("N128_H768_bf16", N=128, H=768, dtype="bf16"),
    Workload("N64_H512_fp32", N=64, H=512, dtype="fp32"),
    Workload("N173_H409_fp32", N=173, H=409, dtype="fp32"),
    Workload("N71_H3571_bf16", N=71, H=3571, dtype="bf16"),
    Workload("N29_H17389_bf16", N=29, H=17389, dtype="bf16"),
]

QUICK_WORKLOADS = [
    Workload("N256_H1024_bf16", N=256, H=1024, dtype="bf16"),
    Workload("N64_H512_fp32", N=64, H=512, dtype="fp32"),
    Workload("N173_H409_fp32", N=173, H=409, dtype="fp32"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # test_rmsnorm.cu fills x, gamma and dz with fillUniform, which draws
    # uniform values in [-2.0, 1.0) (tests/cpp/test_common.cu), and derives
    # rsigma from the forward pass with epsilon=1e-5,
    # i.e. rsigma = rsqrt(mean(x^2) + eps).  rsigma is FP32 regardless of
    # the input dtype (see the `Tensor rsigma({N}, DType::kFloat32)` and the
    # NVTE_CHECK(rsigma.data.dtype == ctype) in rmsnorm_api.cpp).
    dtype = _DTYPES[workload.dtype]
    N, H = workload.N, workload.H

    def uniform(*shape):
        # fillUniform: std::uniform_real_distribution<>(-2.0, 1.0)
        return (torch.rand(*shape, device=device, dtype=torch.float32) * 3.0 - 2.0).to(dtype)

    x = uniform(N, H)
    gamma = uniform(H)
    dz = uniform(N, H)

    eps = 1e-5
    xf = x.float()
    rsigma = torch.rsqrt(xf.pow(2).mean(dim=-1) + eps).contiguous()

    return {"dz": dz, "x": x, "rsigma": rsigma, "gamma": gamma}
