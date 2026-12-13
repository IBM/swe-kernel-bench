# Upstream legal notices.
# Copyright 2023-2024 SGLang Team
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
# SPDX-License-Identifier: Apache-2.0
#
# End upstream legal notices.

"""Workloads for the LTX2 split rotary embedding kernel.

Shapes come from the PR's H200 benchmark table (`B1_S1024_H32_D128` and
`B1_S4096_H16_D128`).  Dtype is BF16 and the layouts follow the dispatch guard in
`apply_split_rotary_emb`: `x` is a 3D contiguous CUDA BF16 tensor of shape
[batch, seq_len, num_heads * head_dim], while `cos`/`sin` are 4D BF16 tensors of
shape [batch, num_heads, seq_len, head_dim // 2].
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch: int
    seq_len: int
    num_heads: int
    head_dim: int


FULL_WORKLOADS = [
    # Both rows of the PR's H200 benchmark table.
    Workload("B1_S1024_H32_D128", batch=1, seq_len=1024, num_heads=32, head_dim=128),
    Workload("B1_S4096_H16_D128", batch=1, seq_len=4096, num_heads=16, head_dim=128),
]

QUICK_WORKLOADS = [
    Workload("B1_S1024_H32_D128", batch=1, seq_len=1024, num_heads=32, head_dim=128),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    batch = workload.batch
    seq_len = workload.seq_len
    num_heads = workload.num_heads
    head_dim = workload.head_dim
    half_dim = head_dim // 2

    # x is the query/key projection output after QK-norm: a contiguous BF16
    # tensor flattened over (num_heads, head_dim).
    x = torch.randn(
        batch, seq_len, num_heads * head_dim, device=device, dtype=torch.bfloat16
    )

    # cos/sin are genuine rotary tables, so their values live in [-1, 1].  Build
    # them from per-(head, token, freq) angles rather than drawing them from a
    # normal distribution, which would put the kernel's inputs outside the range
    # the trigonometric identity assumes.
    angles = torch.rand(
        batch, num_heads, seq_len, half_dim, device=device, dtype=torch.float32
    ) * (2.0 * torch.pi)
    cos = torch.cos(angles).to(torch.bfloat16)
    sin = torch.sin(angles).to(torch.bfloat16)

    return {"x": x, "cos": cos, "sin": sin}
