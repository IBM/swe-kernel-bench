# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for fused silu-mul + per-token-group FP8 quantization.

Shapes come from the PR's own test
(tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py:
 T in [128, 256, 512], N in [128*2, 256*2, 768*2, 2048*2, 7168*2]) and its
microbenchmark (benchmarks/kernels/benchmark_2d_silu_mul_fp8_quant.py:
 T = [128*i for i in 1..15] + [2048*i ...], N in [2048, 4096, 8192]).

Tensor construction mirrors both of those: ``torch.rand((T, N), dtype=bfloat16)``.

Both the PR test and the PR microbenchmark select ``use_ue8m0`` from
``is_deep_gemm_e8m0_used()`` (vllm/utils/deep_gemm.py), which is True on a
Hopper/Blackwell system configured with VLLM_USE_DEEP_GEMM_E8M0 and False otherwise.
Both values are therefore real dispatch configurations of this kernel, so the
workloads below cover each of them (the flag is passed identically to both impls).

Following the microbenchmark's BenchmarkTensors.make, the fp8 quantized output and
the bf16 activation scratch buffer are preallocated outside the timed call (only the
fp32 scale tensor is allocated inside each impl, as both do in the PR).
"""

from dataclasses import dataclass

import torch

GROUP_SIZE = 128


@dataclass
class Workload:
    name: str
    T: int  # num tokens (rows)
    N: int  # gate-up intermediate size (columns); output has N // 2 columns
    use_ue8m0: bool = False


FULL_WORKLOADS = [
    # use_ue8m0=False (is_deep_gemm_e8m0_used() == False)
    # PR test shapes (tests/kernels/moe/...): T in {128, 256, 512}
    Workload("T128_N256", T=128, N=128 * 2),
    Workload("T128_N1536", T=128, N=768 * 2),
    Workload("T256_N4096", T=256, N=2048 * 2),
    Workload("T512_N14336", T=512, N=7168 * 2),
    # PR microbenchmark shapes (benchmarks/kernels/benchmark_2d_silu_mul_fp8_quant.py)
    Workload("T1024_N2048", T=1024, N=2048),
    Workload("T1920_N4096", T=1920, N=4096),
    Workload("T2048_N8192", T=2048, N=8192),
    Workload("T8192_N4096", T=8192, N=4096),
    Workload("T16384_N8192", T=16384, N=8192),
    # use_ue8m0=True (is_deep_gemm_e8m0_used() == True: DeepGEMM E8M0 power-of-two
    # scale rounding, the configuration used on Hopper/Blackwell deployments)
    Workload("T128_N256_ue8m0", T=128, N=128 * 2, use_ue8m0=True),
    Workload("T256_N4096_ue8m0", T=256, N=2048 * 2, use_ue8m0=True),
    Workload("T512_N14336_ue8m0", T=512, N=7168 * 2, use_ue8m0=True),
    Workload("T1920_N4096_ue8m0", T=1920, N=4096, use_ue8m0=True),
    Workload("T2048_N8192_ue8m0", T=2048, N=8192, use_ue8m0=True),
    Workload("T16384_N8192_ue8m0", T=16384, N=8192, use_ue8m0=True),
]

QUICK_WORKLOADS = [
    Workload("T128_N256", T=128, N=128 * 2),
    Workload("T256_N4096", T=256, N=2048 * 2),
    Workload("T2048_N8192", T=2048, N=8192),
    Workload("T256_N4096_ue8m0", T=256, N=2048 * 2, use_ue8m0=True),
    Workload("T2048_N8192_ue8m0", T=2048, N=8192, use_ue8m0=True),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    T, N = workload.T, workload.N
    assert T % GROUP_SIZE == 0
    assert N % (GROUP_SIZE * 2) == 0

    input = torch.rand((T, N), dtype=torch.bfloat16, device=device)

    # Preallocated fp8 quantized output, as the PR's benchmark does for both impls.
    output = torch.rand((T, N // 2), dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    # Preallocated bf16 activation scratch, used by the two-step path only.
    act_out = torch.empty((T, N // 2), dtype=torch.bfloat16, device=device)

    return {
        "input": input,
        "output": output,
        "act_out": act_out,
        "use_ue8m0": workload.use_ue8m0,
    }
