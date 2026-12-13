# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# End upstream legal notices.

"""Recover the original N x K int32 layout from weights packed for tinygemm.

``torch.ops.aten._convert_weight_to_int4pack(t, innerKTiles)`` reorders an N x K
int32 tensor of 4-bit values into the m16n8k16 tensor-core tiled layout

    [N / 8][K / (innerKTiles * 16)][32][innerKTiles / 2]

where lane ``t`` of the warp handling super-tile ``(nTile, kOuterTile)`` packs eight
nibbles taken from row ``n0 = nTile * 8 + t / 4`` at column offsets

    k0 = (kOuterTile * innerKTiles + innerKTile) * 16 + (t % 4) * 2
    k1 = k0 + 16

as ``(v7 << 28) | (v5 << 24) | (v3 << 20) | (v1 << 16) |
     (v6 << 12) | (v4 << 8) | (v2 << 4) | v0`` with

    v0,v1,v2,v3 <- k0, k0 + 1, k0 + 8, k0 + 9
    v4,v5,v6,v7 <- k1, k1 + 1, k1 + 8, k1 + 9

Composing the two gives the bit position of every logical column:

    shift  0 -> k0        shift 16 -> k0 + 1
    shift  4 -> k0 + 8    shift 20 -> k0 + 9
    shift  8 -> k1        shift 24 -> k1 + 1
    shift 12 -> k1 + 8    shift 28 -> k1 + 9

This inverts that mapping with tensor indexing.
"""

import torch

_kNTileSize = 8
_kKTileSize = 16


def source_impl(*, packed_w: torch.Tensor, inner_k_tiles: int) -> torch.Tensor:
    assert packed_w.dim() == 4
    assert packed_w.dtype == torch.int32
    assert packed_w.size(2) == 32
    assert packed_w.size(3) == inner_k_tiles // 2
    assert inner_k_tiles in (2, 4, 8)

    device = packed_w.device
    n_tiles = packed_w.size(0)
    k_super_tiles = packed_w.size(1)
    inner_k_pairs = inner_k_tiles // 2

    N = n_tiles * _kNTileSize
    K = k_super_tiles * inner_k_tiles * _kKTileSize

    # Extract the eight 4-bit values of every packed int32, in ascending bit order.
    shifts = torch.tensor(
        [0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int32, device=device
    )
    packed = packed_w.view(n_tiles, k_super_tiles, 32, inner_k_pairs, 1)
    nibbles = torch.bitwise_and(
        torch.bitwise_right_shift(packed, shifts), 0xF
    )  # [nTiles, kSuperTiles, 32, innerKTiles / 2, 8]

    # Destination coordinates of each of the eight values.
    n_tile = torch.arange(n_tiles, dtype=torch.int64, device=device).view(-1, 1, 1, 1)
    k_outer = torch.arange(k_super_tiles, dtype=torch.int64, device=device).view(
        1, -1, 1, 1
    )
    lane = torch.arange(32, dtype=torch.int64, device=device).view(1, 1, -1, 1)
    inner_pair = torch.arange(inner_k_pairs, dtype=torch.int64, device=device).view(
        1, 1, 1, -1
    )

    n0 = n_tile * _kNTileSize + lane // 4
    k_base0 = (k_outer * inner_k_tiles + inner_pair * 2) * _kKTileSize
    k0 = k_base0 + (lane % 4) * 2
    k1 = k0 + _kKTileSize

    shape = (n_tiles, k_super_tiles, 32, inner_k_pairs)
    n_idx = n0.expand(shape)
    # Logical column holding the nibble at each ascending bit position:
    # k0, k0 + 8, k1, k1 + 8, k0 + 1, k0 + 9, k1 + 1, k1 + 9
    k_cols = torch.stack(
        [
            k0.expand(shape),
            (k0 + 8).expand(shape),
            k1.expand(shape),
            (k1 + 8).expand(shape),
            (k0 + 1).expand(shape),
            (k0 + 9).expand(shape),
            (k1 + 1).expand(shape),
            (k1 + 9).expand(shape),
        ],
        dim=-1,
    )

    out = torch.empty((N, K), dtype=torch.int32, device=device)
    flat_idx = (n_idx.unsqueeze(-1) * K + k_cols).reshape(-1)
    out.view(-1).scatter_(0, flat_idx, nibbles.reshape(-1))

    return out
