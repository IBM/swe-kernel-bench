# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# Upstream attribution: drisspg/transformer_nuggets.
#
# End upstream legal notices.

"""Workloads for 3D mxfp8 weight-scale blocked/swizzle layout conversion.

Shapes are the (E, N, K // block_size) scale tensors from the PR's benchmark
(Llama4 expert weight shapes, block_size=32) and its test parametrization.
"""

from dataclasses import dataclass

import torch

BLOCK_SIZE = 32


@dataclass
class Workload:
    name: str
    E: int  # number of expert groups
    N: int  # rows of each group's scale matrix
    K: int  # columns of each group's scale matrix (K_orig // block_size)


def _wl(E: int, N: int, K_orig: int) -> Workload:
    K = K_orig // BLOCK_SIZE
    return Workload(name=f"E{E}_N{N}_K{K}", E=E, N=N, K=K)


FULL_WORKLOADS = [
    # w1, w3 scaled along K (fwd)
    _wl(1, 8192, 5120),
    _wl(2, 8192, 5120),
    _wl(4, 8192, 5120),
    _wl(8, 8192, 5120),
    _wl(16, 8192, 5120),
    # w2 scaled along K (fwd)
    _wl(1, 5120, 8192),
    _wl(2, 5120, 8192),
    _wl(4, 5120, 8192),
    _wl(8, 5120, 8192),
    _wl(16, 5120, 8192),
]

QUICK_WORKLOADS = [
    _wl(1, 8192, 5120),
    _wl(8, 5120, 8192),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    scale_tensor = torch.randint(
        low=0,
        high=256,
        size=(workload.E, workload.N, workload.K),
        dtype=torch.uint8,
        device=device,
    )
    return {"scale_tensor": scale_tensor}
