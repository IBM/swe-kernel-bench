# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workloads for the mHC fused Sinkhorn-Knopp benchmark."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    s: int  # sequence length
    b: int  # batch size
    n: int  # number of hyper-connection streams (only n=4 supported)
    dtype: torch.dtype
    iters: int  # number of Sinkhorn iterations
    recompute: bool  # recompute f/g history in backward instead of storing it


def _wl(s, b, n, dtype, recompute, iters=20):
    dt = {torch.float32: "fp32", torch.bfloat16: "bf16"}[dtype]
    rc = "recompute" if recompute else "hist"
    return Workload(
        name=f"s{s}_b{b}_n{n}_{dt}_{rc}",
        s=s,
        b=b,
        n=n,
        dtype=dtype,
        iters=iters,
        recompute=recompute,
    )


# (s, b) pairs taken from tests/pytorch/test_mhc.py::mhc_configs, whose
# MHCConfig(b, s, C) entries drive test_mhc_sinkhorn over (s, b, n, n) inputs.
_TEST_SHAPES = [
    (32, 8),
    (128, 8),
    (128, 4),
    (2048, 2),
    (2048, 1),
    (1, 13),
    (512, 8),
    (1024, 4),
    (4096, 2),
]

# (s, b) = (T, B) pairs from the PR's own Sinkhorn benchmark tables, which are
# reported in bf16 on B200 and indexed by M = s*b. The kernel is described there
# as occupancy/launch-bound, so the large M values are the interesting regime.
#   B1_T2048 -> M=2048     B1_T4096 -> M=4096     B1_T8192 / B4_T2048 -> M=8192
#   B4_T4096 / B8_T2048 -> M=16384    B3_T8192 -> M=24576    B4_T8192 -> M=32768
_BENCH_SHAPES = [
    (2048, 1),
    (4096, 1),
    (8192, 1),
    (2048, 4),
    (4096, 4),
    (2048, 8),
    (8192, 3),
    (8192, 4),
]

FULL_WORKLOADS = [
    _wl(s, b, 4, dtype, recompute)
    for (s, b) in _TEST_SHAPES
    for dtype in (torch.float32, torch.bfloat16)
    for recompute in (False, True)
] + [
    # PR benchmark configurations: bf16, both history modes.
    _wl(s, b, 4, torch.bfloat16, recompute)
    for (s, b) in _BENCH_SHAPES
    if (s, b) not in _TEST_SHAPES
    for recompute in (False, True)
]

QUICK_WORKLOADS = [
    _wl(128, 8, 4, torch.float32, True),
    _wl(2048, 2, 4, torch.bfloat16, False),
    # Largest published Sinkhorn benchmark config (B4_T8192, M=32768).
    _wl(8192, 4, 4, torch.bfloat16, True),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # test_mhc_sinkhorn: x = torch.randn(s, b, n, n, device="cuda",
    #                                    requires_grad=True, dtype=dtype)
    s, b, n = workload.s, workload.b, workload.n
    H_res = torch.randn(s, b, n, n, device=device, dtype=workload.dtype)
    # Upstream gradient for the backward pass; the test backprops out.sum(),
    # i.e. an all-ones cotangent.
    grad_out = torch.ones(s, b, n, n, device=device, dtype=workload.dtype)
    return {
        "H_res": H_res,
        "grad_out": grad_out,
        "n": n,
        "iters": workload.iters,
        "recompute": workload.recompute,
    }
