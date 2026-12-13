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

"""Workloads for the varlen scatter-to-padded benchmark.

Shapes and mask construction follow the PR's own correctness test
(``python/sglang/jit_kernel/tests/diffusion/test_varlen_pack_pad.py``):
joint text+image self-attention where each batch row keeps a prefix of
``valid_txt_lens[b]`` text tokens plus the whole image side.
"""

from dataclasses import dataclass, field
from typing import List

import torch


@dataclass
class Workload:
    name: str
    bs: int
    s_txt: int
    s_img: int
    num_heads: int
    head_dim: int
    valid_txt_lens: List[int] = field(default_factory=list)
    dtype: torch.dtype = torch.bfloat16


# (bs, s_txt, s_img, num_heads, head_dim, valid_txt_lens) from the PR test's
# SHAPES table, in both dtypes the test parametrizes over.
_SHAPES = [
    ("small_c2", 2, 64, 128, 4, 64, [32, 48]),
    ("prod_c2", 2, 256, 1024, 24, 128, [128, 200]),
    ("all_valid_b1", 1, 64, 128, 4, 64, [64]),
    ("all_valid_b4", 4, 64, 128, 4, 64, [64, 64, 64, 64]),
    ("c8_prod", 8, 256, 4096, 24, 128, [128, 200, 256, 100, 50, 256, 256, 50]),
    # one batch with zero valid text tokens (image side still valid)
    ("zero_txt_one_batch", 2, 64, 128, 4, 64, [0, 32]),
    # bs=1 with no text validity (only image rows packed)
    ("bs1_zero_txt", 1, 64, 128, 4, 64, [0]),
]

FULL_WORKLOADS = [
    Workload(
        name=f"{nm}_{'bf16' if dt is torch.bfloat16 else 'fp16'}",
        bs=bs,
        s_txt=s_txt,
        s_img=s_img,
        num_heads=h,
        head_dim=d,
        valid_txt_lens=vt,
        dtype=dt,
    )
    for (nm, bs, s_txt, s_img, h, d, vt) in _SHAPES
    for dt in (torch.bfloat16, torch.float16)
]

# The test's own "quick" CI subset.
_QUICK_NAMES = {"small_c2_bf16", "prod_c2_bf16", "all_valid_b4_bf16"}
QUICK_WORKLOADS = [w for w in FULL_WORKLOADS if w.name in _QUICK_NAMES]


def _build_mask(bs, s_txt, s_img, valid_txt_lens, device):
    """Text prefix of length ``valid_txt_lens[b]`` valid, image side all valid."""
    s = s_txt + s_img
    mask = torch.zeros(bs, s, dtype=torch.bool, device=device)
    for b, vt in enumerate(valid_txt_lens):
        mask[b, :vt] = True
        mask[b, s_txt:] = True
    return mask


def _build_inv_indices(indices, total_rows):
    """For each padded row in ``[B*S]``, its pack index, or ``-1`` if masked."""
    n_valid = indices.shape[0]
    inv = torch.full((total_rows,), -1, dtype=torch.int32, device=indices.device)
    inv[indices.long()] = torch.arange(
        n_valid, dtype=torch.int32, device=indices.device
    )
    return inv


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    bs = workload.bs
    s = workload.s_txt + workload.s_img

    mask = _build_mask(
        bs, workload.s_txt, workload.s_img, workload.valid_txt_lens, device
    )
    # Mask metadata is built once per request, outside the timed region.
    indices = mask.reshape(-1).nonzero(as_tuple=False).flatten()
    inv_indices = _build_inv_indices(indices, bs * s)
    n_valid = indices.shape[0]

    out_unpad = torch.randn(
        n_valid,
        workload.num_heads,
        workload.head_dim,
        dtype=workload.dtype,
        device=device,
    )

    return {
        "out_unpad": out_unpad,
        "indices": indices,
        "inv_indices": inv_indices,
        "batch_size": bs,
        "seqlen": s,
    }
