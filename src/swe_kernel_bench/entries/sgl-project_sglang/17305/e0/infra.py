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
# Upstream attribution: hao-ai-lab/FastVideo, vllm-project/vllm.
#
# End upstream legal notices.

"""Workloads for the tiled one-pass RMSNorm kernel.

Shapes and tensor construction follow the micro-benchmark in the PR body:

    for head_size in [32, 64, 128]:
        dtype = torch.bfloat16
        seq_lens = [1 << i for i in range(10, 19)]
        inputs = [torch.randn(seq_len, 40, head_size, dtype=dtype, device=device)
                  for seq_len in seq_lens]
        weight = torch.randn(head_size, dtype=dtype, device=device)
        ... rms_norm_kernel(input, weight, eps=1e-6)

The dispatch guard added by the PR (``x.shape[-1] <= 128`` in
``RMSNorm.forward_cuda``) is respected: every workload uses a head dim <= 128.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    seq_len: int
    num_heads: int
    head_size: int
    dtype: torch.dtype = torch.bfloat16


# The PR sweeps seq_len = 1<<10 .. 1<<18 with num_heads=40 for each of
# head_size in {32, 64, 128}. A representative span of that sweep is kept:
# the smallest, a mid, and the largest seq_len for every head size.
FULL_WORKLOADS = [
    Workload("S1024_H40_D32", seq_len=1024, num_heads=40, head_size=32),
    Workload("S16384_H40_D32", seq_len=16384, num_heads=40, head_size=32),
    Workload("S262144_H40_D32", seq_len=262144, num_heads=40, head_size=32),
    Workload("S1024_H40_D64", seq_len=1024, num_heads=40, head_size=64),
    Workload("S16384_H40_D64", seq_len=16384, num_heads=40, head_size=64),
    Workload("S262144_H40_D64", seq_len=262144, num_heads=40, head_size=64),
    Workload("S1024_H40_D128", seq_len=1024, num_heads=40, head_size=128),
    Workload("S16384_H40_D128", seq_len=16384, num_heads=40, head_size=128),
    Workload("S262144_H40_D128", seq_len=262144, num_heads=40, head_size=128),
]

QUICK_WORKLOADS = [
    Workload("S1024_H40_D64", seq_len=1024, num_heads=40, head_size=64),
    Workload("S16384_H40_D128", seq_len=16384, num_heads=40, head_size=128),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    x = torch.randn(
        workload.seq_len,
        workload.num_heads,
        workload.head_size,
        dtype=workload.dtype,
        device=device,
    )
    weight = torch.randn(workload.head_size, dtype=workload.dtype, device=device)
    return {"x": x, "weight": weight, "eps": 1e-6}
