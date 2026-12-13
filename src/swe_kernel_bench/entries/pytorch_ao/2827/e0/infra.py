# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# Upstream attribution: drisspg/transformer_nuggets.
#
# End upstream legal notices.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    M: int
    K: int
    block_size: int
    dtype: torch.dtype
    # Zero out one scaling group, exercising the EPS guard against divide-by-zero.
    zero_first_group: bool = False


FULL_WORKLOADS = [
    # Unit test shape (test_triton_quantize_fp8_act_quant_lhs), both block sizes.
    Workload("M4096_K1024_bs128_fp32", M=4096, K=1024, block_size=128,
             dtype=torch.float32, zero_first_group=True),
    Workload("M4096_K1024_bs256_fp32", M=4096, K=1024, block_size=256,
             dtype=torch.float32, zero_first_group=True),
    # Llama4 shapes from bench_linear_fwd_bwd.py, as seen by the LHS act quant:
    # forward quantizes x (M, K); backward quantizes grad_output (M, N).
    Workload("llama4_M16640_K8192_bf16", M=16640, K=8192, block_size=128,
             dtype=torch.bfloat16),
    Workload("llama4_M16640_K5120_bf16", M=16640, K=5120, block_size=128,
             dtype=torch.bfloat16),
]

QUICK_WORKLOADS = [
    Workload("M4096_K1024_bs128_fp32", M=4096, K=1024, block_size=128,
             dtype=torch.float32, zero_first_group=True),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    x = torch.randn(workload.M, workload.K, dtype=workload.dtype, device=device)
    if workload.zero_first_group:
        x[0, : workload.block_size] = 0.0
    return {"x": x, "block_size": workload.block_size, "dtype": torch.float8_e4m3fn}
