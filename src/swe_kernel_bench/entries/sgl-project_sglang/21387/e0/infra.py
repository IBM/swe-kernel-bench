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
# End upstream legal notices.

"""Workloads for the diffusion interleaved rotary embedding kernel."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    bsz: int          # 0 means the 3D [num_tokens, num_heads, head_size] layout
    num_tokens: int
    num_heads: int
    head_size: int
    dtype: torch.dtype = torch.bfloat16


FULL_WORKLOADS = [
    Workload("bsz1_t115200_h24_d128", bsz=1, num_tokens=115200, num_heads=24, head_size=128),
    Workload("bsz1_t32760_h12_d128", bsz=1, num_tokens=32760, num_heads=12, head_size=128),
    Workload("bsz2_t4096_h24_d128", bsz=2, num_tokens=4096, num_heads=24, head_size=128),
    Workload("bsz1_t4096_h32_d64", bsz=1, num_tokens=4096, num_heads=32, head_size=64),
    Workload("t4096_h24_d128_3d", bsz=0, num_tokens=4096, num_heads=24, head_size=128),
]

QUICK_WORKLOADS = [
    Workload("bsz2_t4096_h24_d128", bsz=2, num_tokens=4096, num_heads=24, head_size=128),
    Workload("t4096_h24_d128_3d", bsz=0, num_tokens=4096, num_heads=24, head_size=128),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = workload.dtype
    head_size = workload.head_size
    num_tokens = workload.num_tokens

    if workload.bsz == 0:
        shape = (num_tokens, workload.num_heads, head_size)
        cos_rows = num_tokens
    else:
        shape = (workload.bsz, num_tokens, workload.num_heads, head_size)
        cos_rows = num_tokens

    x = torch.randn(shape, dtype=dtype, device=device)

    # cos/sin come from the standard inverse-frequency RoPE cache:
    # inv_freq = 1 / base ** (arange(0, rotary_dim, 2) / rotary_dim), freqs = t outer inv_freq.
    inv_freq = 1.0 / (
        10000.0
        ** (torch.arange(0, head_size, 2, dtype=torch.float32, device=device) / head_size)
    )
    t = torch.arange(cos_rows, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)

    return {"x": x, "cos": cos, "sin": sin, "interleaved": True}
