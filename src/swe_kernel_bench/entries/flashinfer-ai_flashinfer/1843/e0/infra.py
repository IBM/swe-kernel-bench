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

"""Workloads for QK RMSNorm on [batch_size, num_heads, head_dim] tensors."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    num_heads: int
    head_dim: int
    contiguous: bool = True
    dtype: torch.dtype = torch.float16


FULL_WORKLOADS = [
    Workload("b1_h4_d128_contig", batch_size=1, num_heads=4, head_dim=128),
    Workload("b19_h7_d64_contig", batch_size=19, num_heads=7, head_dim=64),
    Workload("b99_h16_d128_contig", batch_size=99, num_heads=16, head_dim=128),
    Workload("b989_h16_d128_contig", batch_size=989, num_heads=16, head_dim=128),
    Workload("b989_h7_d256_contig", batch_size=989, num_heads=7, head_dim=256),
    Workload("b989_h16_d512_contig", batch_size=989, num_heads=16, head_dim=512),
    Workload(
        "b99_h16_d128_noncontig",
        batch_size=99,
        num_heads=16,
        head_dim=128,
        contiguous=False,
    ),
    Workload(
        "b989_h16_d128_noncontig",
        batch_size=989,
        num_heads=16,
        head_dim=128,
        contiguous=False,
    ),
    Workload(
        "b989_h16_d512_noncontig",
        batch_size=989,
        num_heads=16,
        head_dim=512,
        contiguous=False,
    ),
]

QUICK_WORKLOADS = [
    Workload("b19_h7_d64_contig", batch_size=19, num_heads=7, head_dim=64),
    Workload("b989_h16_d128_contig", batch_size=989, num_heads=16, head_dim=128),
    Workload(
        "b989_h16_d128_noncontig",
        batch_size=989,
        num_heads=16,
        head_dim=128,
        contiguous=False,
    ),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    b, h, d = workload.batch_size, workload.num_heads, workload.head_dim
    if workload.contiguous:
        x = torch.randn(b, h, d, device=device).to(workload.dtype)
    else:
        # q may be a slice of a packed qkv buffer: [batch_size, :num_heads, head_dim]
        x = torch.randn(b, h * 2, d, device=device).to(workload.dtype)
        x = x[:, :h, :d]
    w = torch.randn(d, device=device).to(workload.dtype)
    return {"input": x, "weight": w, "eps": 1e-6}
