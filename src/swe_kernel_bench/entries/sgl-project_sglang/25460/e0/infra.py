# Upstream legal notices.
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# End upstream legal notices.

"""Workloads for the MLA prefill FP8 quantize.

Both call sites quantize a BF16 tensor to FP8 e4m3 with the default (unit)
scale and let the callee allocate the output. Two tensor layouts occur:

* ``v_slice`` — ``kv.view(-1, num_local_heads, qk_nope_head_dim + v_head_dim)[..., qk_nope_head_dim:]``,
  a non-contiguous last-dim slice view of the ``kv_b_proj`` output.
* ``kv_a`` — the contiguous ``[tokens, kv_lora_rank]`` latent written to the
  FP8 KV cache.

Head dims are the MLA values used by the sibling FP8 quantize kernel's test on
this same prefill call path ((qk_nope, qk_rope, v_head) = (128, 64, 128),
kv_lora_rank = 512); token counts and head counts are drawn from that test's
BATCH_SIZES / NUM_HEADS sweeps.
"""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class Workload:
    name: str
    tokens: int
    # "v_slice": strided view kv[..., qk_nope:]; "kv_a": contiguous 2D latent
    layout: str
    inner: int
    num_heads: Optional[int] = None
    # leading (sliced-off) width of the packed buffer, for layout="v_slice"
    prefix: int = 0


_QK_NOPE = 128
_V_HEAD = 128
_KV_LORA_RANK = 512

FULL_WORKLOADS = [
    # v = kv[..., qk_nope:] strided views; token counts cross the BLOCK_M
    # 2048 / 16384 thresholds, head counts from the sibling test's NUM_HEADS.
    Workload("v_slice_t64_h32", tokens=64, layout="v_slice", inner=_V_HEAD,
             num_heads=32, prefix=_QK_NOPE),
    Workload("v_slice_t1024_h16", tokens=1024, layout="v_slice", inner=_V_HEAD,
             num_heads=16, prefix=_QK_NOPE),
    Workload("v_slice_t1024_h32", tokens=1024, layout="v_slice", inner=_V_HEAD,
             num_heads=32, prefix=_QK_NOPE),
    Workload("v_slice_t4096_h32", tokens=4096, layout="v_slice", inner=_V_HEAD,
             num_heads=32, prefix=_QK_NOPE),
    Workload("v_slice_t16384_h64", tokens=16384, layout="v_slice", inner=_V_HEAD,
             num_heads=64, prefix=_QK_NOPE),
    # kv_a latent, contiguous [tokens, kv_lora_rank]
    Workload("kv_a_t1024", tokens=1024, layout="kv_a", inner=_KV_LORA_RANK),
    Workload("kv_a_t4096", tokens=4096, layout="kv_a", inner=_KV_LORA_RANK),
    Workload("kv_a_t16384", tokens=16384, layout="kv_a", inner=_KV_LORA_RANK),
]

QUICK_WORKLOADS = [
    Workload("v_slice_t1024_h32", tokens=1024, layout="v_slice", inner=_V_HEAD,
             num_heads=32, prefix=_QK_NOPE),
    Workload("kv_a_t4096", tokens=4096, layout="kv_a", inner=_KV_LORA_RANK),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    torch.manual_seed(0)

    if workload.layout == "v_slice":
        packed = torch.randn(
            (workload.tokens, workload.num_heads, workload.prefix + workload.inner),
            dtype=torch.bfloat16,
            device=device,
        )
        x = packed[..., workload.prefix :]
    else:
        x = torch.randn(
            (workload.tokens, workload.inner), dtype=torch.bfloat16, device=device
        )

    return {"x": x}
