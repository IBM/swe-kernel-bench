# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workloads for the mHC H-matrix scaling op.

Shapes come from ``mhc_configs`` in tests/pytorch/test_mhc.py, which parameterizes
on (b, s, C, n=4); this op depends only on M = s * b and n, so configurations
differing only in C collapse to one workload.  Input construction mirrors
``test_mhc_scale``, which runs fp32 only for this op.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    b: int          # batch size
    s: int          # sequence length
    n: int = 4      # number of hyper-connection streams (only n=4 is supported)

    @property
    def M(self) -> int:
        return self.s * self.b

    @property
    def N(self) -> int:
        return 2 * self.n + self.n * self.n


def _wl(b: int, s: int, n: int = 4) -> Workload:
    return Workload(f"b{b}_s{s}_n{n}_M{b * s}", b=b, s=s, n=n)


FULL_WORKLOADS = [
    _wl(13, 1),      # M = 13
    _wl(7, 1),       # M = 7
    _wl(8, 1),       # M = 8
    _wl(8, 32),      # M = 256
    _wl(4, 128),     # M = 512
    _wl(8, 128),     # M = 1024
    _wl(1, 2048),    # M = 2048
    _wl(8, 512),     # M = 4096
    _wl(4, 1024),    # M = 4096
    _wl(2, 2048),    # M = 4096
    _wl(2, 4096),    # M = 8192
]

QUICK_WORKLOADS = [
    _wl(8, 32),      # M = 256
    _wl(2, 2048),    # M = 4096
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Mirrors the tensor construction in test_mhc_scale (tests/pytorch/test_mhc.py):
    # H is a (M, 32) padded buffer whose first N columns are valid, alpha/beta are
    # standard normal, and ms is a strictly positive mean-square (|randn| + 1).
    M, n, N = workload.M, workload.n, workload.N
    dtype = torch.float32

    H_padded = torch.randn(M, 32, device=device, dtype=dtype)
    alpha = torch.randn(3, device=device, dtype=dtype)
    beta = torch.randn(1, N, device=device, dtype=dtype)
    ms = torch.randn(M, device=device, dtype=dtype).abs() + 1.0

    # Upstream gradient in the padded (M, 32) layout the fused backward receives.
    # The test backpropagates cat([H_pre, H_post, H_res], -1).sum(), i.e. ones on
    # the valid columns and nothing on the padding.
    grad_out = torch.ones(M, 32, device=device, dtype=dtype)
    grad_out[:, N:] = 0.0

    return {
        "H_padded": H_padded,
        "alpha": alpha,
        "beta": beta,
        "ms": ms,
        "grad_out": grad_out,
        "n": n,
    }
