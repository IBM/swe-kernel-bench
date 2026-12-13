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

"""Workloads for NVFP4 KV cache dequantization."""

from dataclasses import dataclass

import torch

NVFP4_BLOCK_SIZE = 16


@dataclass
class Workload:
    name: str
    M: int
    K: int
    dtype: torch.dtype


# Shapes and dtypes from tests/utils/test_fp4_kv_quantization.py:
#   SHAPES = [(128, 64), (256, 128), (1, 32), (2048, 2048)]
#   DTYPES = [torch.bfloat16, torch.float16]
FULL_WORKLOADS = [
    Workload("M1_K32_bf16", M=1, K=32, dtype=torch.bfloat16),
    Workload("M128_K64_bf16", M=128, K=64, dtype=torch.bfloat16),
    Workload("M256_K128_bf16", M=256, K=128, dtype=torch.bfloat16),
    Workload("M2048_K2048_bf16", M=2048, K=2048, dtype=torch.bfloat16),
    Workload("M1_K32_fp16", M=1, K=32, dtype=torch.float16),
    Workload("M128_K64_fp16", M=128, K=64, dtype=torch.float16),
    Workload("M256_K128_fp16", M=256, K=128, dtype=torch.float16),
    Workload("M2048_K2048_fp16", M=2048, K=2048, dtype=torch.float16),
]

QUICK_WORKLOADS = [
    Workload("M128_K64_bf16", M=128, K=64, dtype=torch.bfloat16),
    Workload("M2048_K2048_fp16", M=2048, K=2048, dtype=torch.float16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    M, K = workload.M, workload.K

    # Packed FP4 data: each byte holds two E2M1 nibbles (any value 0-255 is valid).
    fp4_data = torch.randint(0, 256, (M, K // 2), dtype=torch.uint8, device=device)

    # Per-block FP8 E4M3 scales stored as raw bytes. Restricted to [1, 120) so the
    # byte pattern is always a finite, non-NaN E4M3 value.
    block_scales = torch.randint(
        1, 120, (M, K // NVFP4_BLOCK_SIZE), dtype=torch.uint8, device=device
    )

    global_scale = torch.tensor([0.5], dtype=torch.float32, device=device)

    return {
        "fp4_data": fp4_data,
        "block_scales": block_scales,
        "global_scale": global_scale,
        "output_dtype": workload.dtype,
    }
