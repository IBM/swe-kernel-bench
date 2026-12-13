# Upstream legal notices.
# Copyright (c) 2024 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# End upstream legal notices.

"""Workloads for the fused SiLU-and-multiply activation.

Shapes follow the repository's activation test matrix, which draws the input as
``torch.randn(batch_size, seq_len, 2 * dim)`` in fp16 with
``dim in {128, 256, 512, 2048, 4096, 11008, 16384}``,
``batch_size in {1, 2, 4, 8, 16}`` and ``seq_len in {1, ..., 512}``.
The kernel under test operates on a 2D ``(b, 2 * d)`` view, so the leading
``batch_size * seq_len`` token dimensions are flattened into rows.
"""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class Workload:
    name: str
    b: int          # number of rows (batch_size * seq_len tokens)
    d: int          # half of the input's last dimension
    dtype: torch.dtype = torch.float16
    o_dtype: Optional[torch.dtype] = None   # None -> same as input dtype
    x_scale: bool = False
    o_scale: bool = False


FULL_WORKLOADS = [
    # Unscaled fp16/bf16: the pre-existing fused CUDA activation kernel is the baseline.
    Workload("b1_d128_fp16", b=1, d=128),
    Workload("b128_d4096_fp16", b=128, d=4096),
    Workload("b2048_d4096_fp16", b=2048, d=4096),
    Workload("b2048_d11008_fp16", b=2048, d=11008),
    Workload("b8192_d16384_fp16", b=8192, d=16384),
    Workload("b2048_d4096_bf16", b=2048, d=4096, dtype=torch.bfloat16),
    Workload("b8192_d16384_bf16", b=8192, d=16384, dtype=torch.bfloat16),
    # Scaled / quantized: no pre-existing fused kernel, the unfused reference is the baseline.
    Workload(
        "b2048_d4096_fp16_xscale",
        b=2048, d=4096, dtype=torch.float16, x_scale=True,
    ),
    Workload(
        "b2048_d4096_fp8_out",
        b=2048, d=4096, dtype=torch.float16,
        o_dtype=torch.float8_e4m3fn, x_scale=True, o_scale=True,
    ),
    Workload(
        "b8192_d16384_fp8_out",
        b=8192, d=16384, dtype=torch.float16,
        o_dtype=torch.float8_e4m3fn, x_scale=True, o_scale=True,
    ),
]

QUICK_WORKLOADS = [
    Workload("b1_d128_fp16", b=1, d=128),
    Workload("b128_d4096_fp16", b=128, d=4096),
    Workload(
        "b2048_d4096_fp8_out",
        b=2048, d=4096, dtype=torch.float16,
        o_dtype=torch.float8_e4m3fn, x_scale=True, o_scale=True,
    ),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    x = torch.randn(workload.b, 2 * workload.d, device=device, dtype=workload.dtype)

    x_scale = None
    if workload.x_scale:
        # A scalar dequantization scale, as produced by a per-tensor quantizer.
        x_scale = torch.tensor(0.5, device=device, dtype=torch.float32)

    o_scale = None
    if workload.o_scale:
        # If the scale of `x` is `x_scale`, the scale applied to the output is the
        # square of that, as the sigmoid function ranges in (0, 1).
        o_scale = torch.tensor(1.0 / (0.5 * 0.5), device=device, dtype=torch.float32)

    return {
        "x": x,
        "x_scale": x_scale,
        "o_scale": o_scale,
        "dtype": workload.o_dtype,
    }
