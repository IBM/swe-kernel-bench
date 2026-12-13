# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# End upstream legal notices.

"""Workloads for the reduction-based FP8 dynamic tensorwise conversion kernels."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    M: int
    N: int
    dtype: torch.dtype


# Shapes come from the float8nocompile benchmark harness
# (input_shapes = [(2**4, 4096), (2**8, 4096), (2**12, 4096), (2**16, 4096)],
#  high_precision_dtypes = [torch.float32, torch.bfloat16]) and from the kernel
# unit test (input_shape in [(32, 32), (512, 512), (4096, 4096)], bfloat16).
FULL_WORKLOADS = [
    Workload("shape32x32_bf16", M=32, N=32, dtype=torch.bfloat16),
    Workload("shape512x512_bf16", M=512, N=512, dtype=torch.bfloat16),
    Workload("shape16x4096_bf16", M=16, N=4096, dtype=torch.bfloat16),
    Workload("shape16x4096_fp32", M=16, N=4096, dtype=torch.float32),
    Workload("shape256x4096_bf16", M=256, N=4096, dtype=torch.bfloat16),
    Workload("shape256x4096_fp32", M=256, N=4096, dtype=torch.float32),
    Workload("shape4096x4096_bf16", M=4096, N=4096, dtype=torch.bfloat16),
    Workload("shape4096x4096_fp32", M=4096, N=4096, dtype=torch.float32),
    Workload("shape65536x4096_bf16", M=65536, N=4096, dtype=torch.bfloat16),
]

QUICK_WORKLOADS = [
    Workload("shape512x512_bf16", M=512, N=512, dtype=torch.bfloat16),
    Workload("shape4096x4096_bf16", M=4096, N=4096, dtype=torch.bfloat16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # The benchmark and unit test both build the high precision input with
    # torch.randn(*input_shape, dtype=high_precision_dtype, device="cuda").
    hp_tensor = torch.randn(
        workload.M, workload.N, dtype=workload.dtype, device=device
    ).contiguous()
    return {"hp_tensor": hp_tensor, "fp8_dtype": torch.float8_e4m3fn}
