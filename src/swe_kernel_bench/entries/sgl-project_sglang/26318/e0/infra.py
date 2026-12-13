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

"""Workloads for the varlen Q/K/V pack (unpad) op.

Shapes and mask construction follow the PR's own test table
(``test_varlen_pack_pad.py``): joint text+image sequences where each batch row
has ``valid_txt_lens[b]`` valid text tokens followed by an all-valid image
block, so ``S = s_txt + s_img``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class Workload:
    name: str
    bs: int
    s_txt: int
    s_img: int
    num_heads: int
    head_dim: int
    valid_txt_lens: list[int] = field(default_factory=list)
    dtype: torch.dtype = torch.bfloat16


FULL_WORKLOADS = [
    Workload("small_c2", bs=2, s_txt=64, s_img=128, num_heads=4, head_dim=64,
             valid_txt_lens=[32, 48]),
    Workload("prod_c2", bs=2, s_txt=256, s_img=1024, num_heads=24, head_dim=128,
             valid_txt_lens=[128, 200]),
    Workload("all_valid_b1", bs=1, s_txt=64, s_img=128, num_heads=4, head_dim=64,
             valid_txt_lens=[64]),
    Workload("all_valid_b4", bs=4, s_txt=64, s_img=128, num_heads=4, head_dim=64,
             valid_txt_lens=[64, 64, 64, 64]),
    Workload("c8_prod", bs=8, s_txt=256, s_img=4096, num_heads=24, head_dim=128,
             valid_txt_lens=[128, 200, 256, 100, 50, 256, 256, 50]),
    Workload("zero_txt_one_batch", bs=2, s_txt=64, s_img=128, num_heads=4,
             head_dim=64, valid_txt_lens=[0, 32]),
    Workload("bs1_zero_txt", bs=1, s_txt=64, s_img=128, num_heads=4, head_dim=64,
             valid_txt_lens=[0]),
    Workload("prod_c2_fp16", bs=2, s_txt=256, s_img=1024, num_heads=24,
             head_dim=128, valid_txt_lens=[128, 200], dtype=torch.float16),
]

QUICK_WORKLOADS = [
    Workload("small_c2", bs=2, s_txt=64, s_img=128, num_heads=4, head_dim=64,
             valid_txt_lens=[32, 48]),
    Workload("prod_c2", bs=2, s_txt=256, s_img=1024, num_heads=24, head_dim=128,
             valid_txt_lens=[128, 200]),
    Workload("all_valid_b4", bs=4, s_txt=64, s_img=128, num_heads=4, head_dim=64,
             valid_txt_lens=[64, 64, 64, 64]),
]


def _build_mask(bs, s_txt, s_img, valid_txt_lens, device):
    s = s_txt + s_img
    mask = torch.zeros(bs, s, dtype=torch.bool, device=device)
    for b, vt in enumerate(valid_txt_lens):
        mask[b, :vt] = True
        mask[b, s_txt:] = True
    return mask


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    bs = workload.bs
    s = workload.s_txt + workload.s_img
    h, d = workload.num_heads, workload.head_dim

    mask = _build_mask(bs, workload.s_txt, workload.s_img,
                       workload.valid_txt_lens, device)
    indices = mask.reshape(-1).nonzero(as_tuple=False).flatten()

    shape = (bs, s, h, d)
    return {
        "q": torch.randn(shape, dtype=workload.dtype, device=device),
        "k": torch.randn(shape, dtype=workload.dtype, device=device),
        "v": torch.randn(shape, dtype=workload.dtype, device=device),
        "indices": indices,
    }
