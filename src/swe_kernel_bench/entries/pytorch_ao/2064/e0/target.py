# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# End upstream legal notices.

"""
Triton kernel for scaling a high precision tensor to float8 using "jagged"
rowwise scales (i.e., separate scales for each group/subtensor as determined by
the offsets).
"""

from typing import Tuple

import torch
import triton
import triton.language as tl

EPS = 1e-12

FP8_DTYPE_MAP = {
    torch.int8: tl.int8,
    torch.int16: tl.int16,
    torch.int32: tl.int32,
    torch.int64: tl.int64,
    torch.float8_e4m3fn: tl.float8e4nv,
    torch.float8_e5m2: tl.float8e5,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}

block_sizes = [128, 256]
kernel_configs_2D = [
    triton.Config(
        {"BLOCK_SIZE_ROWS": block_size_rows, "BLOCK_SIZE_COLS": block_size_cols}
    )
    for block_size_rows in block_sizes
    for block_size_cols in block_sizes
]


@triton.autotune(configs=kernel_configs_2D, key=["num_elements"])
@triton.jit
def _triton_fp8_row_major_jagged_rowwise_scales(
    input_ptr,
    offsets_ptr,
    out_ptr,
    scales_ptr,
    M: int,
    K: int,
    stride_input_row: int,
    stride_input_col: int,
    stride_output_row: int,
    stride_output_col: int,
    num_elements: int,
    fp8_dtype_min: tl.constexpr,
    fp8_dtype_max: tl.constexpr,
    input_dtype: tl.constexpr,
    output_dtype: tl.constexpr,
    round_scales_to_power_of_2: tl.constexpr,
    BLOCK_SIZE_ROWS: tl.constexpr,
    BLOCK_SIZE_COLS: tl.constexpr,
    EPS: tl.constexpr,
):
    # parallel across rows and groups (offsets)
    block_row_id = tl.program_id(axis=0)
    offset_idx = tl.program_id(axis=1)

    # determine start and end column idx for this group
    group_col_start_idx = tl.load(
        offsets_ptr + offset_idx - 1, mask=offset_idx > 0, other=0
    )
    group_col_end_idx = tl.load(offsets_ptr + offset_idx)
    block_row_offs = block_row_id * BLOCK_SIZE_ROWS + tl.arange(0, BLOCK_SIZE_ROWS)

    # compute rowwise amaxes for this group
    # PR head has dtype=input_dtype here; triton>=3.7 returns fp32 from
    # tl.max over bf16 and rejects the loop-carried type change, so the
    # accumulator is declared fp32. A max never rounds, so the values are
    # identical to the input-dtype accumulator's.
    amax_buffer = tl.zeros((BLOCK_SIZE_ROWS,), dtype=tl.float32)
    for col_start_idx in range(group_col_start_idx, group_col_end_idx, BLOCK_SIZE_COLS):
        block_col_offs = col_start_idx + tl.arange(0, BLOCK_SIZE_COLS)
        block_offs = (
            block_row_offs[:, None] * stride_input_row
            + block_col_offs[None, :] * stride_input_col
        )
        block_mask = (block_row_offs[:, None] < M) & (
            block_col_offs[None, :] < group_col_end_idx
        )
        data = tl.load(input_ptr + block_offs, mask=block_mask, other=0.0).to(
            input_dtype
        )
        amax_buffer = tl.maximum(amax_buffer, tl.max(tl.abs(data), axis=1))

    # compute rowwise scales for this group. round scales to nearest power of 2.
    amax_buffer = amax_buffer.to(tl.float64)
    scales = (fp8_dtype_max / tl.clamp(amax_buffer, min=EPS, max=float("inf"))).to(
        tl.float32
    )
    if round_scales_to_power_of_2:
        scales = tl.exp2(tl.floor(tl.log2(scales)))

    # store rowwise scales for each group in contiguous memory:
    # [group0_row0, group_0_row1, ..., group2_row0, group2_row1]
    scales_offs = block_row_offs + (M * offset_idx)
    scales_mask = tl.arange(0, BLOCK_SIZE_ROWS) < M
    tl.store(scales_ptr + scales_offs, scales, mask=scales_mask)

    # perform float8 conversion for this group
    for col_start_idx in range(group_col_start_idx, group_col_end_idx, BLOCK_SIZE_COLS):
        block_col_offs = col_start_idx + tl.arange(0, BLOCK_SIZE_COLS)
        block_offs = (
            block_row_offs[:, None] * stride_input_row
            + block_col_offs[None, :] * stride_input_col
        )
        block_mask = (block_row_offs[:, None] < M) & (
            block_col_offs[None, :] < group_col_end_idx
        )
        data = tl.load(input_ptr + block_offs, mask=block_mask, other=0.0).to(
            input_dtype
        )
        scaled_data = data * scales[:, None]
        fp8_data = tl.clamp(scaled_data, min=fp8_dtype_min, max=fp8_dtype_max).to(
            output_dtype
        )
        out_offs = (
            block_row_offs[:, None] * stride_output_row
            + block_col_offs[None, :] * stride_output_col
        )
        tl.store(out_ptr + out_offs, fp8_data, mask=block_mask)


def optimized_impl(
    *,
    hp_tensor: torch.Tensor,
    offsets: torch.Tensor,
    output_dtype: torch.dtype = torch.float8_e4m3fn,
    round_scales_to_power_of_2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Converts a high precision tensor to a float8 tensor in row-major memory layout,
    using 'jagged' rowwise scales (i.e., separate scales for each group/subtensor as
    determined by the offsets).

    Args:
        - hp_tensor: 2D high precision tensor to be converted
        - offsets: end index for each group/subtensor along dim 0
        - output_dtype: desired float8 dtype for the output tensor
        - round_scales_to_power_of_2: boolean indicating if scales should be rounded
            down to the nearest power of 2.
    Returns:
        - float8 tensor
        - jagged rowwise scales (i.e., rowwise scales for each group)
    """
    assert hp_tensor.ndim == 2, "input tensor must be 2D"
    assert hp_tensor.is_contiguous(), "input tensor must be contiguous"

    num_elements = hp_tensor.numel()
    tl_input_dtype = FP8_DTYPE_MAP[hp_tensor.dtype]
    tl_output_dtype = FP8_DTYPE_MAP[output_dtype]

    fp8_dtype_min = torch.finfo(output_dtype).min
    fp8_dtype_max = torch.finfo(output_dtype).max

    m, k = hp_tensor.shape
    n_groups = offsets.numel()

    # allocate on-device buffers for output and scales
    output_buffer = torch.empty_like(
        hp_tensor, dtype=output_dtype, device=hp_tensor.device
    )
    scales_buffer = torch.empty(
        (m * n_groups), dtype=torch.float32, device=hp_tensor.device
    )

    # parallelize across rows and groups (offsets)
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_SIZE_ROWS"]),
        offsets.numel(),
    )
    _triton_fp8_row_major_jagged_rowwise_scales[grid](
        hp_tensor,
        offsets,
        output_buffer,
        scales_buffer,
        m,
        k,
        hp_tensor.stride(0),
        hp_tensor.stride(1),
        output_buffer.stride(0),
        output_buffer.stride(1),
        num_elements,
        fp8_dtype_min,
        fp8_dtype_max,
        tl_input_dtype,
        tl_output_dtype,
        round_scales_to_power_of_2,
        EPS=EPS,
    )
    return output_buffer, scales_buffer
