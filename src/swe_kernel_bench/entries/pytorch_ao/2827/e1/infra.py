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


FULL_WORKLOADS = [
    # test_triton_quantize_fp8_act_quant_rhs shapes
    Workload("M4096_K1024_bs128_fp32", M=4096, K=1024, block_size=128, dtype=torch.float32),
    Workload("M4096_K1024_bs256_fp32", M=4096, K=1024, block_size=256, dtype=torch.float32),
    # Llama4 linear fwd/bwd benchmark shapes (input activation x, bf16)
    Workload("M16640_K8192_bs128_bf16", M=16640, K=8192, block_size=128, dtype=torch.bfloat16),
    Workload("M16640_K5120_bs128_bf16", M=16640, K=5120, block_size=128, dtype=torch.bfloat16),
]

QUICK_WORKLOADS = [
    Workload("M4096_K1024_bs128_fp32", M=4096, K=1024, block_size=128, dtype=torch.float32),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    x = torch.randn(workload.M, workload.K, dtype=workload.dtype, device=device)
    # Zero out one block, so if nan guards/EPS are not applied the quantized
    # tensor will have NaNs due to division by 0.
    bs = workload.block_size
    x[:bs, :bs] = 0.0
    return {"x": x, "block_size": workload.block_size}
