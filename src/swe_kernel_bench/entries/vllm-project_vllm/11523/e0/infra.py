# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the block-wise W8A8 FP8 GEMM.

Shapes are taken from the PR's own test
(tests/kernels/test_block_fp8.py::test_w8a8_block_fp8_matmul), which
parametrizes M in [1, 7, 83, 512, 2048], N in [128, 512, 1024, 4096, 7748,
13824], K in [256, 4096, 5120, 3884, 13824] with BLOCK_SIZE = [[128, 128]] and
OUT_DTYPES = [torch.bfloat16].  The N=4608 / K=7168 shape is the DeepSeek-V3
TP8 shape called out in the comment at the top of that test file.

Weight construction (B, Bs) follows that test exactly.  Activations follow the
PR's other test of the same kernel path,
test_w8a8_block_fp8_fused_moe, which builds them as ``torch.randn(...) / 10``
and then per-token-group quantizes them -- the regime the kernel actually sees
in production, where ``As`` are the per-token-group scales emitted by
``per_token_group_quant_fp8`` rather than an independent random draw.
"""

from dataclasses import dataclass
from typing import List

import torch


@dataclass
class Workload:
    name: str
    M: int
    N: int
    K: int
    block_n: int = 128
    block_k: int = 128
    out_dtype: torch.dtype = torch.bfloat16


FULL_WORKLOADS = [
    # small / decode-ish token counts
    Workload("M1_N128_K256", M=1, N=128, K=256),
    Workload("M7_N512_K4096", M=7, N=512, K=4096),
    Workload("M83_N1024_K5120", M=83, N=1024, K=5120),
    # non-multiple-of-block K (3884) and N (7748) from the test grid
    Workload("M512_N7748_K3884", M=512, N=7748, K=3884),
    # prefill-sized
    Workload("M512_N4096_K4096", M=512, N=4096, K=4096),
    Workload("M2048_N4096_K4096", M=2048, N=4096, K=4096),
    # DeepSeek-V3 TP8 gemm shape (intermediate 18432*2/8=4608, hidden 7168)
    Workload("M512_N4608_K7168_dsv3", M=512, N=4608, K=7168),
    Workload("M2048_N4608_K7168_dsv3", M=2048, N=4608, K=7168),
]

QUICK_WORKLOADS = [
    Workload("M1_N128_K256", M=1, N=128, K=256),
    Workload("M83_N1024_K5120", M=83, N=1024, K=5120),
    Workload("M512_N4096_K4096", M=512, N=4096, K=4096),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    M, N, K = workload.M, workload.N, workload.K
    block_n, block_k = workload.block_n, workload.block_k

    factor_for_scale = 1e-2
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max, fp8_min = fp8_info.max, fp8_info.min

    # Activations: realistic pre-quantization activation tensor (as in the PR's
    # fused-moe test, `torch.randn(...) / 10`), then per-token-group quantized
    # the way the production path does it.  This makes `As` the genuine
    # per-token-group scales that pair with the fp8 codes in `A`, instead of an
    # independent random scale multiplying already-full-range fp8 values.
    k_tiles = (K + block_k - 1) // block_k
    a = torch.randn(M, K, dtype=torch.float32, device=device) / 10
    # Per-token-group amax over each block_k-wide group along K.  K is not
    # always a multiple of block_k (e.g. K=3884 in the PR's grid), so the final
    # group is a partial one and is scaled by its own amax.
    As = torch.empty(M, k_tiles, dtype=torch.float32, device=device)
    A_scaled = torch.empty_like(a)
    for i in range(k_tiles):
        lo, hi = i * block_k, min((i + 1) * block_k, K)
        grp = a[:, lo:hi]
        amax = grp.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-10)
        s_i = amax / fp8_max
        As[:, i:i + 1] = s_i
        A_scaled[:, lo:hi] = grp / s_i
    A_fp8 = A_scaled.clamp(min=fp8_min,
                           max=fp8_max).to(torch.float8_e4m3fn).contiguous()

    # Weights: exactly as the PR's matmul test constructs them.
    B_fp32 = (torch.rand(N, K, dtype=torch.float32, device=device) -
              0.5) * 2 * fp8_max
    B_fp8 = B_fp32.clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)

    n_tiles = (N + block_n - 1) // block_n
    Bs = torch.rand(n_tiles, k_tiles, dtype=torch.float32,
                    device=device) * factor_for_scale

    block_size: List[int] = [block_n, block_k]

    return {
        "A": A_fp8,
        "B": B_fp8,
        "As": As,
        "Bs": Bs,
        "block_size": block_size,
        "output_dtype": workload.out_dtype,
    }
