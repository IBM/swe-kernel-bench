# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Upstream attribution: sgl-project/sglang.
#
# End upstream legal notices.

"""Workloads for per-token-group FP8 quantization."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_dim: int
    group_size: int
    dtype: torch.dtype = torch.bfloat16
    # input construction used by the test the shapes come from:
    #   "randn8" -> torch.randn(shape, dtype) * 8
    #   "rand"   -> torch.rand(shape, dtype)
    dist: str = "randn8"


FULL_WORKLOADS = [
    # shapes x group sizes from the correctness test the PR adds,
    # tests/kernels/quantization/test_per_token_group_quant.py: shape in
    # [(32, 128), (64, 256), (16, 512)], group_size in [64, 128].
    Workload("t32_h128_g64", num_tokens=32, hidden_dim=128, group_size=64),
    Workload("t32_h128_g128", num_tokens=32, hidden_dim=128, group_size=128),
    Workload("t64_h256_g64", num_tokens=64, hidden_dim=256, group_size=64),
    Workload("t64_h256_g128", num_tokens=64, hidden_dim=256, group_size=128),
    Workload("t16_h512_g128", num_tokens=16, hidden_dim=512, group_size=128),
    # Larger shapes from the pre-existing test of this same function,
    # tests/kernels/quantization/test_block_fp8.py::test_per_token_group_quant_fp8:
    # NUM_TOKENS = [7, 2050], D = [512, 4096, 5120, 13824],
    # GROUP_SIZE = [64, 128, 512], dtype bfloat16, and its input construction
    # torch.rand(num_tokens, d, dtype=dtype).
    Workload("t7_h512_g64", num_tokens=7, hidden_dim=512, group_size=64,
             dist="rand"),
    Workload("t2050_h512_g128", num_tokens=2050, hidden_dim=512, group_size=128,
             dist="rand"),
    Workload("t2050_h4096_g128", num_tokens=2050, hidden_dim=4096,
             group_size=128, dist="rand"),
    Workload("t2050_h5120_g512", num_tokens=2050, hidden_dim=5120,
             group_size=512, dist="rand"),
    Workload("t2050_h13824_g128", num_tokens=2050, hidden_dim=13824,
             group_size=128, dist="rand"),
]

QUICK_WORKLOADS = [
    Workload("t32_h128_g64", num_tokens=32, hidden_dim=128, group_size=64),
    Workload("t2050_h4096_g128", num_tokens=2050, hidden_dim=4096,
             group_size=128, dist="rand"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    shape = (workload.num_tokens, workload.hidden_dim)
    if workload.dist == "rand":
        x = torch.rand(shape, device=device, dtype=workload.dtype)
    else:
        x = torch.randn(shape, device=device, dtype=workload.dtype) * 8
    return {"x": x, "group_size": workload.group_size, "eps": 1e-10}
