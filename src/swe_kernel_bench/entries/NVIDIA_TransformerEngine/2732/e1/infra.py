# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Workloads for column-wise MXFP8 scale_inv unswizzle (GEMM-swizzled -> compact column-major).

The operation works on a scaling-factor buffer of ``m * k`` E8M0 bytes, where ``m`` is the
padded row extent (a multiple of the 128-wide scaling-factor tile) and ``k`` is the padded
column extent (a multiple of the 4-deep scaling-factor tile).

Shapes are derived from the raw ``{M, K}`` MXFP8 data shapes exercised by the column-wise
(32x1 scaling mode) unswizzle tests. Each ``{M, K}`` pair is combined with a transpose flag,
so the data shape under test is ``{M, K}`` or ``{K, M}``; both orientations of a pair are
test parameters. For a data shape ``(d0, d1)`` the column-wise compact scale_inv shape is
``(ceil_to_mult(ceil(d0 / 32), 4), ceil_to_mult(d1, 128))``, and the kernel is invoked with
``m = shape[1]``, ``k = shape[0]``.
"""

from dataclasses import dataclass

import torch


SF_TILE_DIM_M = 128
SF_TILE_DIM_K = 4
MXFP8_BLOCK_SIZE = 32


def _divup_to_multiple(x: int, mult: int) -> int:
    return ((x + mult - 1) // mult) * mult


def _colwise_scale_dims(data_dim0: int, data_dim1: int) -> tuple:
    """Column-wise MXFP8 compact scale_inv shape for a raw data shape."""
    scale_dim_0 = _divup_to_multiple(
        (data_dim0 + MXFP8_BLOCK_SIZE - 1) // MXFP8_BLOCK_SIZE, SF_TILE_DIM_K
    )
    scale_dim_1 = _divup_to_multiple(data_dim1, SF_TILE_DIM_M)
    return scale_dim_0, scale_dim_1


@dataclass
class Workload:
    name: str
    M: int  # padded row extent of the scaling-factor matrix (multiple of 128)
    K: int  # padded column extent of the scaling-factor matrix (multiple of 4)


def _wl(name: str, data_dim0: int, data_dim1: int) -> Workload:
    scale_dim_0, scale_dim_1 = _colwise_scale_dims(data_dim0, data_dim1)
    return Workload(name=name, M=scale_dim_1, K=scale_dim_0)


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Swizzled scale_inv holds E8M0 exponent bytes; the tests fill them with
    # uniform integers in [0, 127].
    swizzled = torch.randint(
        0, 128, (workload.M * workload.K,), dtype=torch.uint8, device=device
    )
    return {"swizzled": swizzled, "M": workload.M, "K": workload.K}


FULL_WORKLOADS = [
    # Aligned: data (128, 128) -> m=128, k=4
    _wl("data128x128", 128, 128),
    # Large M (16896 = 132 * 128) in the scaling-factor row dimension -> m=16896, k=4
    _wl("data128x16896", 128, 16896),
    # Large K -> m=128, k=528
    _wl("data16896x128", 16896, 128),
    # M-padding only: data M=160 -> scale-K 8
    _wl("data160x128", 160, 128),
    # scale-K padding only: data K=96 -> K/32 = 3, padded to 4
    _wl("data128x96", 128, 96),
    # Both dims padded
    _wl("data160x96", 160, 96),
    # Large in both dimensions -> m=16896, k=528
    _wl("data16896x16896", 16896, 16896),
    # Transposed orientation of the {160, 128} shape (data K=160 -> scale-M padded to
    # 256, i.e. two m-tiles): the only case here with vec_load_size == 2.
    _wl("data128x160", 128, 160),
]

QUICK_WORKLOADS = [
    _wl("data128x128", 128, 128),
    _wl("data160x128", 160, 128),
    _wl("data16896x128", 16896, 128),
]
