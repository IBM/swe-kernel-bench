# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Workloads for packed-int4 -> int8 unpacking.

Two families, both taken from the PR:

1. The five shapes the PR's own unpack test parametrizes
   (tests/unittest/_torch/thop/parallel/test_weight_only_quant_ops.py:31-44,
   `(8, 16), (4, 32), (1, 1), (3, 5, 7), (2, 3, 4, 9)`), with the same
   `torch.randint(-128, 128, shape, dtype=torch.int8)` construction.

2. Per-expert W4A8 MoE weight matrices, which is the production call site the CUDA branch
   accelerates (tests/unittest/_torch/modules/moe/quantize_utils.py::W4A8AWQRefGatedMLPFusedMoE
   ._unpack_weights, called once per expert per projection). The packed shapes come from
   W4A8AWQQuantizeUtil.create_weights in the same file: in W4A8_CUSTOM mode
   w1/w3 are `(intermediate_size, hidden_size // 2)` and w2 is
   `(hidden_size, intermediate_size // 2)`, filled with
   `torch.randint(-128, 127, shape, dtype=torch.int8)`. hidden_size / intermediate_size are the
   named model configurations the W4A8_AWQ MoE tests run over
   (tests/unittest/_torch/modules/moe/test_moe_backend.py:336-350): DeepSeek-V3
   (7168, 2048), Qwen1.5-MoE-A2.7B (2048, 1408) and Grok-1 (6144, 32768).
   Each workload is a single expert's single projection, matching the per-expert loop.
"""

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class Workload:
    name: str
    shape: Tuple[int, ...]


FULL_WORKLOADS = [
    # --- shapes parametrized by the PR's unpack test ---
    Workload("packed_1x1", shape=(1, 1)),
    Workload("packed_8x16", shape=(8, 16)),
    Workload("packed_4x32", shape=(4, 32)),
    Workload("packed_3x5x7", shape=(3, 5, 7)),
    Workload("packed_2x3x4x9", shape=(2, 3, 4, 9)),
    # --- per-expert W4A8_CUSTOM MoE weight matrices (one expert, one projection) ---
    # Qwen1.5-MoE-A2.7B: hidden=2048, intermediate=1408
    Workload("moe_qwen15_w1", shape=(1408, 1024)),
    Workload("moe_qwen15_w2", shape=(2048, 704)),
    # DeepSeek-V3: hidden=7168, intermediate=2048
    Workload("moe_dsv3_w1", shape=(2048, 3584)),
    Workload("moe_dsv3_w2", shape=(7168, 1024)),
    # Grok-1: hidden=6144, intermediate=32768 (largest single-expert projection)
    Workload("moe_grok1_w1", shape=(32768, 3072)),
    Workload("moe_grok1_w2", shape=(6144, 16384)),
]

QUICK_WORKLOADS = [
    Workload("packed_8x16", shape=(8, 16)),
    Workload("packed_2x3x4x9", shape=(2, 3, 4, 9)),
    Workload("moe_dsv3_w1", shape=(2048, 3584)),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Matches the construction the PR's unpack test and the W4A8 MoE weight creation use:
    # every int8 bit pattern is a valid pair of packed signed 4-bit values.
    weight = torch.randint(-128, 128, workload.shape, dtype=torch.int8, device=device)
    return {"weight": weight}
