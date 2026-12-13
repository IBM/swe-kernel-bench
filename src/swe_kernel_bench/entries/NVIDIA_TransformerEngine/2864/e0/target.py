# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Fused grouped dbias + dscales Triton kernel."""

from typing import Sequence, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_dbias_dscales_kernel(
    dy_ptr,
    scales_ptr,
    bias_ptr,
    dbias_ptr,
    dscales_ptr,
    offsets_ptr,
    hidden,
    N_ROW_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused kernel: dbias[g] = sum_i(dy[i]*scales[i]),  dscales[i] = dot(dy[i], bias[g]).

    Grid: (num_groups, N_ROW_SPLITS, cdiv(hidden, BLOCK_H)).

    Each CTA computes the actual group size from device-side offsets,
    divides row tiles evenly among N_ROW_SPLITS, and loops only over
    its share.  The loop bound is dynamic (no constexpr) so it adapts
    to each group's size -- no wasted iterations, no host-device sync.

    - dbias: accumulated in registers, one atomic-add at the end
      (N_ROW_SPLITS contributors per group).
    - dscales: atomic-add per iteration across column tiles
      (cdiv(hidden, BLOCK_H) contributors per element).
    """
    group_idx = tl.program_id(0)
    row_split = tl.program_id(1)
    col_block = tl.program_id(2)

    row_start = tl.load(offsets_ptr + group_idx)
    row_end = tl.load(offsets_ptr + group_idx + 1)

    group_rows = row_end - row_start
    total_tiles = (group_rows + BLOCK_M - 1) // BLOCK_M
    tiles_per_split = (total_tiles + N_ROW_SPLITS - 1) // N_ROW_SPLITS
    my_tile_start = row_split * tiles_per_split

    col_offs = col_block * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = col_offs < hidden

    bias_vals = tl.load(
        bias_ptr + group_idx * hidden + col_offs,
        mask=col_mask,
        other=0.0,
    ).to(tl.float32)

    dbias_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    row_offs = tl.arange(0, BLOCK_M)

    for local_tile in range(tiles_per_split):
        tile_idx = my_tile_start + local_tile
        global_rows = row_start + tile_idx * BLOCK_M + row_offs
        row_mask = global_rows < row_end
        tile_mask = row_mask[:, None] & col_mask[None, :]

        dy_tile = tl.load(
            dy_ptr + global_rows[:, None] * hidden + col_offs[None, :],
            mask=tile_mask,
            other=0.0,
        ).to(tl.float32)

        scales_vals = tl.load(scales_ptr + global_rows, mask=row_mask, other=0.0)

        dbias_acc += tl.sum(dy_tile * scales_vals[:, None], axis=0)

        dscales_partial = tl.sum(dy_tile * bias_vals[None, :], axis=1)
        tl.atomic_add(
            dscales_ptr + global_rows,
            dscales_partial,
            mask=row_mask,
        )

    tl.atomic_add(
        dbias_ptr + group_idx * hidden + col_offs,
        dbias_acc,
        mask=col_mask,
    )


def _compute_grouped_dbias_dscales(
    dy: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    dbias: torch.Tensor = None,
    dscales: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute dbias and dscales via a single fused Triton kernel.

    Computes the following, where token *i* belongs to group *g(i)*:

        dbias[g, j]  += sum_{i in group g} dy[i, j] * scales[i]
        dscales[i]   += sum_j dy[i, j] * bias[g(i), j]
    """
    num_groups = bias.shape[0]
    hidden = dy.shape[1]
    total_tokens = dy.shape[0]

    if dbias is None:
        dbias = torch.zeros(num_groups, hidden, dtype=torch.float32, device=dy.device)
    else:
        assert (
            dbias.dtype == torch.float32
        ), f"_compute_grouped_dbias_dscales: dbias must be float32, got {dbias.dtype}"
    if dscales is None:
        dscales = torch.zeros(total_tokens, dtype=torch.float32, device=dy.device)
    else:
        assert (
            dscales.dtype == torch.float32
        ), f"_compute_grouped_dbias_dscales: dscales must be float32, got {dscales.dtype}"

    BLOCK_M = 128
    BLOCK_H = 128
    N_ROW_SPLITS = 4

    grid = (
        num_groups,
        N_ROW_SPLITS,
        triton.cdiv(hidden, BLOCK_H),
    )

    _grouped_dbias_dscales_kernel[grid](
        dy,
        scales,
        bias,
        dbias,
        dscales,
        offsets,
        hidden,
        N_ROW_SPLITS=N_ROW_SPLITS,
        BLOCK_M=BLOCK_M,
        BLOCK_H=BLOCK_H,
        num_warps=4,
        num_stages=2,
    )

    return dbias, dscales


def optimized_impl(
    *,
    dy: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    split_sizes: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """dbias[g] = sum_i(dy[i] * scales[i]), dscales[i] = dot(dy[i], bias[g(i)])."""
    return _compute_grouped_dbias_dscales(dy, scales, bias, offsets)
