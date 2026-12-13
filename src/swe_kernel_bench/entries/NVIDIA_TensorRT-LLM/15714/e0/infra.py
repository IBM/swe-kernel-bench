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

"""Workloads for unswizzled MXFP4 weight dequantization.

Shapes and input construction follow
tests/unittest/_torch/thop/parallel/test_weight_only_quant_ops.py:
  n, k in [(8, 256), (4, 512), (1, 128), (16, 1024)], group_size in [32, 128].

Weights are arbitrary uint8 (any byte is a valid pair of e2m1 codes). Scales are
uint8 e8m0 exponents restricted to [118, 135) so the decoded 2^(e-127) factor
stays in a stable finite range (neither NaN at 0xFF nor Inf), as the test does.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    n: int
    k: int
    group_size: int


FULL_WORKLOADS = [
    # Shapes from the PR's own GPU-vs-CPU golden test.
    Workload("n8_k256_g32", n=8, k=256, group_size=32),
    Workload("n4_k512_g32", n=4, k=512, group_size=32),
    Workload("n1_k128_g32", n=1, k=128, group_size=32),
    Workload("n16_k1024_g32", n=16, k=1024, group_size=32),
    Workload("n8_k256_g128", n=8, k=256, group_size=128),
    Workload("n4_k512_g128", n=4, k=512, group_size=128),
    Workload("n1_k128_g128", n=1, k=128, group_size=128),
    Workload("n16_k1024_g128", n=16, k=1024, group_size=128),
    # MoE-scale expert weights. quantize_utils.py load_weights calls this op once
    # per projection, so a single weight is (out_features, in_features): w1/w3 are
    # (intermediate_size, hidden_size) and w2 is (hidden_size, intermediate_size).
    # Sizes come from test_moe_module.py's CI_MOE_MODEL_CONFIGS:
    #   MoeModelConfig(128, 4, 2880, 2880)  # GPT-OSS-120B -> w1 (2880, 2880)
    #   MoeModelConfig(256, 6, 4096, 2048)  # DeepSeek-V4-Flash -> w1 (2048, 4096)
    Workload("n2880_k2880_g32", n=2880, k=2880, group_size=32),
    Workload("n2048_k4096_g32", n=2048, k=4096, group_size=32),
]

QUICK_WORKLOADS = [
    Workload("n8_k256_g32", n=8, k=256, group_size=32),
    Workload("n16_k1024_g128", n=16, k=1024, group_size=128),
    Workload("n2880_k2880_g32", n=2880, k=2880, group_size=32),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    n, k, group_size = workload.n, workload.k, workload.group_size

    # weight: (n, k/2), two packed e2m1 codes per byte -> any uint8 value is valid.
    weight = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device)

    # scale: (n, k/group_size), interpreted as e8m0 (2^(e-127)).
    scale = torch.randint(118, 135, (n, k // group_size), dtype=torch.uint8, device=device)

    return {"weight": weight, "scale": scale, "group_size": group_size}
