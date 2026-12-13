# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the moe_sum topk reduction."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    topk: int
    hidden: int
    dtype: torch.dtype = torch.bfloat16
    layout: str = "contig"


# Two groups of workloads, each taken whole from the PR:
#   * the PR perf table rows: bf16, hidden=6144, topk=8, tokens 8192 and 100000
#     (229 -> 131 us and 3127 -> 1546 us).
#   * cells of the test_moe_sum Cartesian matrix in tests/kernels/moe/test_moe.py
#     (m in {1, 33, 222} x topk in {2, 6, 8} x k in {128, 511, 1024} x
#      dtype in {fp32, bf16} x layout in {contig, transpose, slice}).
# Plus one topk=5 cell: the PR states it verified "topk 1-16" across the
# vectorized, runtime and scalar paths, and 5 is not one of the compile-time
# specializations (1/2/4/6/8/9), so it exercises the runtime-topk branch.
FULL_WORKLOADS = [
    # PR perf table (bf16, hidden=6144, topk=8).
    Workload("t8192_topk8_h6144_bf16", num_tokens=8192, topk=8, hidden=6144),
    Workload("t100000_topk8_h6144_bf16", num_tokens=100000, topk=8, hidden=6144),
    # test_moe_sum matrix cells.
    Workload("m222_topk8_k1024_bf16", num_tokens=222, topk=8, hidden=1024),
    Workload("m222_topk8_k511_bf16", num_tokens=222, topk=8, hidden=511),
    Workload("m222_topk8_k1024_fp32", num_tokens=222, topk=8, hidden=1024,
             dtype=torch.float32),
    Workload("m222_topk6_k1024_bf16", num_tokens=222, topk=6, hidden=1024),
    Workload("m33_topk2_k128_fp32", num_tokens=33, topk=2, hidden=128,
             dtype=torch.float32),
    # topk=5: aligned + vectorizable, but not a compile-time specialization.
    Workload("m222_topk5_k1024_bf16", num_tokens=222, topk=5, hidden=1024),
    Workload("m222_topk8_k1024_bf16_transpose", num_tokens=222, topk=8,
             hidden=1024, layout="transpose"),
    Workload("m222_topk8_k1024_bf16_slice", num_tokens=222, topk=8, hidden=1024,
             layout="slice"),
]

QUICK_WORKLOADS = [
    Workload("t8192_topk8_h6144_bf16", num_tokens=8192, topk=8, hidden=6144),
    Workload("m222_topk8_k511_bf16", num_tokens=222, topk=8, hidden=511),
    Workload("m222_topk5_k1024_bf16", num_tokens=222, topk=5, hidden=1024),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    m, topk, k, dtype = (
        workload.num_tokens,
        workload.topk,
        workload.hidden,
        workload.dtype,
    )
    # Tensor construction follows test_moe_sum: plain randn, with the two
    # non-contiguous layouts built by transpose / topk-slice.
    if workload.layout == "transpose":
        inp = torch.randn((m, k, topk), device=device, dtype=dtype).transpose(1, 2)
    elif workload.layout == "slice":
        inp = torch.randn((m, 2 * topk, k), device=device, dtype=dtype)[:, ::2, :]
    else:
        inp = torch.randn((m, topk, k), device=device, dtype=dtype)
    output = torch.empty((m, k), device=device, dtype=dtype)
    return {"input": inp, "output": output}
