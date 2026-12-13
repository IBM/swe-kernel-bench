# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

"""Workloads for bf16 -> fp8_e4m3 per-tensor quantization.

Shapes come from the PR's microbenchmark table for
``static_quantize_e4m3_per_tensor`` / ``quantize_e4m3_per_tensor``:

    | Shape          | Kernel      |
    |----------------|-------------|
    | [75600, 5120]  | `attn_main` |
    | [512, 5120]    | `cross_kv`  |
    | [75600, 13824] | `ffn_down`  |

plus the ``m = n = 11`` shape used by the test that covers this code path,
``tests/unittest/trt/quantization/test_fp8_quantization.py::
test_quantization_per_tensor_scales``. 11*11 = 121 is not a multiple of 8, so
it exercises the scalar tail of the vectorized kernel.
"""

from dataclasses import dataclass

import torch

# FP8_E4M3_MAX as used by tests/unittest/trt/quantization/test_fp8_quantization.py
FP8_E4M3_MAX = 448.0


@dataclass
class Workload:
    name: str
    m: int
    n: int


FULL_WORKLOADS = [
    # Tail case (numel % 8 != 0) from test_quantization_per_tensor_scales.
    Workload("m11_n11", m=11, n=11),
    # PR microbenchmark shapes.
    Workload("cross_kv_512x5120", m=512, n=5120),
    Workload("attn_main_75600x5120", m=75600, n=5120),
    Workload("ffn_down_75600x13824", m=75600, n=13824),
]

QUICK_WORKLOADS = [
    Workload("m11_n11", m=11, n=11),
    Workload("cross_kv_512x5120", m=512, n=5120),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # The test builds the input with torch.randn in the tested dtype (bf16 here)
    # and derives the per-tensor scale as max(|A|) / FP8_E4M3_MAX.
    x = torch.randn((workload.m, workload.n), dtype=torch.bfloat16, device=device)
    scale = (x.flatten().float().abs().max().view(1, 1) / FP8_E4M3_MAX)
    return {"input": x, "input_scale": scale}
