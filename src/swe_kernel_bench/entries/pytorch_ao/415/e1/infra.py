# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# End upstream legal notices.

"""Workloads for unpacking tensor-core-tiled int4 weights to the N x K logical layout.

Shapes and input construction follow test/test_ops.py at the PR revision:
SHAPES = [(4096, 4096), (4096, 11008), (11008, 4096), (4096, 14336), (14336, 4096)]
INNERKTILES = [2, 4, 8], with
    t = torch.randint(0, 16, dtype=torch.int, size=shape, device="cuda")
    packed_w = torch.ops.aten._convert_weight_to_int4pack(t, inner_k_tiles)

Since the PR was written, aten::_convert_weight_to_int4pack changed its input
convention from an int32 [N, K] tensor to a uint8 [N, K / 2] tensor holding two 4-bit
values per byte (logical column 2j in the high nibble, 2j + 1 in the low nibble). The
packed int32 output layout is unchanged - upstream states the result equals
"v[7] | v[5] | v[3] | v[1] | v[6] | v[4] | v[2] | v[0] ... when using int32 weight as
input" - so the packed tensor produced below is bit-identical to the PR-era one. The
nibble pre-pack here only restores the PR's original input to that op.
"""

from dataclasses import dataclass

import torch

kTileSizeN = 8
kTileSizeK = 16


@dataclass
class Workload:
    name: str
    N: int
    K: int
    inner_k_tiles: int


_SHAPES = [
    (4096, 4096),
    # Llama 2 GEMM shapes
    (4096, 11008),
    (11008, 4096),
    # Llama 3 GEMM shapes
    (4096, 14336),
    (14336, 4096),
]
_INNERKTILES = [2, 4, 8]

FULL_WORKLOADS = [
    Workload(name=f"N{N}_K{K}_ikt{ikt}", N=N, K=K, inner_k_tiles=ikt)
    for (N, K) in _SHAPES
    for ikt in _INNERKTILES
]

QUICK_WORKLOADS = [
    Workload(name="N4096_K4096_ikt2", N=4096, K=4096, inner_k_tiles=2),
    Workload(name="N4096_K4096_ikt8", N=4096, K=4096, inner_k_tiles=8),
    Workload(name="N11008_K4096_ikt4", N=11008, K=4096, inner_k_tiles=4),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    N, K, inner_k_tiles = workload.N, workload.K, workload.inner_k_tiles
    assert K % (inner_k_tiles * kTileSizeK) == 0 and N % kTileSizeN == 0

    t = torch.randint(0, 16, dtype=torch.int, size=(N, K), device=device)

    # Pack pairs of 4-bit values into bytes for the current signature of
    # aten::_convert_weight_to_int4pack: byte j = (t[:, 2j] << 4) | t[:, 2j + 1].
    t_u8 = t.to(torch.uint8)
    packed_u8 = (t_u8[:, ::2] << 4) | t_u8[:, 1::2]
    packed_w = torch.ops.aten._convert_weight_to_int4pack(
        packed_u8.contiguous(), inner_k_tiles
    )

    return {"packed_w": packed_w, "inner_k_tiles": inner_k_tiles}
