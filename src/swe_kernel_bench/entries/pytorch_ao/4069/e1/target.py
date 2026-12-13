# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
#
# End upstream legal notices.

"""
Triton kernel for scaling high precision tensors to float8 using "jagged"
column-wise scales, fused so that two tensors sharing the same row count and
group offsets are quantized in a single kernel launch.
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
    torch.float8_e4m3fnuz: tl.float8e4b8,
    torch.float8_e5m2: tl.float8e5,
    torch.float8_e5m2fnuz: tl.float8e5b16,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}

kernel_configs_2D_dual = [
    triton.Config(
        {"BLOCK_SIZE": 32, "BLOCK_SIZE_ITER": 128},
        num_warps=4,
        num_stages=3,
    )
]


@triton.autotune(configs=kernel_configs_2D_dual, key=["K", "N_GROUPS"])
@triton.jit
def _triton_fp8_per_group_colwise_scales_dual_kernel(
    # Tensor 1 (e.g. padded_grad_output): shape (K, N1)
    input_ptr_1,
    out_ptr_1,
    scales_ptr_1,
    N1: tl.int64,
    stride_input_row_1: tl.int64,
    stride_input_col_1: tl.int64,
    stride_output_row_1: tl.int64,
    stride_output_col_1: tl.int64,
    # Tensor 2 (e.g. padded_A): shape (K, N2)
    input_ptr_2,
    out_ptr_2,
    scales_ptr_2,
    N2: tl.int64,
    stride_input_row_2: tl.int64,
    stride_input_col_2: tl.int64,
    stride_output_row_2: tl.int64,
    stride_output_col_2: tl.int64,
    # Shared: group offsets and dimensions
    offsets_ptr,
    K: tl.int64,
    N_GROUPS: tl.int64,
    fp8_dtype_min: tl.constexpr,
    fp8_dtype_max: tl.constexpr,
    input_dtype_1: tl.constexpr,
    input_dtype_2: tl.constexpr,
    output_dtype: tl.constexpr,
    round_scales_to_power_of_2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE_ITER: tl.constexpr,
    EPS: tl.constexpr,
):
    block_col_id = tl.program_id(axis=0)
    offset_idx = tl.program_id(axis=1)

    # Load group row boundaries (shared between both tensors)
    group_row_start_idx = tl.load(
        offsets_ptr + offset_idx - 1, mask=offset_idx > 0, other=0
    )
    group_row_end_idx = tl.load(offsets_ptr + offset_idx)
    block_col_offs = (block_col_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)

    # Each block may be responsible for tensor_1, tensor_2, or both,
    # depending on their respective column counts.
    n1_blocks = tl.cdiv(N1, BLOCK_SIZE)
    n2_blocks = tl.cdiv(N2, BLOCK_SIZE)
    process_1 = block_col_id < n1_blocks
    process_2 = block_col_id < n2_blocks

    # Pass 1: compute colwise amaxes — row loops for both tensors are merged
    # so each row is visited only once per tensor pair per block.
    amax_buffer_1 = tl.zeros((BLOCK_SIZE,), dtype=input_dtype_1)
    amax_buffer_2 = tl.zeros((BLOCK_SIZE,), dtype=input_dtype_2)
    for row_start_idx in range(group_row_start_idx, group_row_end_idx, BLOCK_SIZE_ITER):
        block_row_offs = (row_start_idx + tl.arange(0, BLOCK_SIZE_ITER)).to(tl.int64)
        row_mask = block_row_offs < group_row_end_idx

        if process_1:
            block_offs_1 = (
                block_row_offs[:, None] * stride_input_row_1
                + block_col_offs[None, :] * stride_input_col_1
            )
            mask_1 = row_mask[:, None] & (block_col_offs[None, :] < N1)
            data_1 = tl.load(input_ptr_1 + block_offs_1, mask=mask_1, other=0.0).to(
                input_dtype_1
            )
            amax_buffer_1 = tl.maximum(
                amax_buffer_1, tl.max(tl.abs(data_1), axis=0)
            ).to(input_dtype_1)

        if process_2:
            block_offs_2 = (
                block_row_offs[:, None] * stride_input_row_2
                + block_col_offs[None, :] * stride_input_col_2
            )
            mask_2 = row_mask[:, None] & (block_col_offs[None, :] < N2)
            data_2 = tl.load(input_ptr_2 + block_offs_2, mask=mask_2, other=0.0).to(
                input_dtype_2
            )
            amax_buffer_2 = tl.maximum(
                amax_buffer_2, tl.max(tl.abs(data_2), axis=0)
            ).to(input_dtype_2)

    # Compute scales and store
    scales_1 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    scales_2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    if process_1:
        amax_f64_1 = amax_buffer_1.to(tl.float64)
        scales_1 = (
            fp8_dtype_max / tl.clamp(amax_f64_1, min=EPS, max=float("inf"))
        ).to(tl.float32)
        if round_scales_to_power_of_2:
            scales_1 = tl.exp2(tl.floor(tl.log2(scales_1)))
        scales_offs_1 = block_col_offs + (N1 * offset_idx)
        tl.store(
            scales_ptr_1 + scales_offs_1,
            scales_1,
            mask=block_col_offs < N1,
        )

    if process_2:
        amax_f64_2 = amax_buffer_2.to(tl.float64)
        scales_2 = (
            fp8_dtype_max / tl.clamp(amax_f64_2, min=EPS, max=float("inf"))
        ).to(tl.float32)
        if round_scales_to_power_of_2:
            scales_2 = tl.exp2(tl.floor(tl.log2(scales_2)))
        scales_offs_2 = block_col_offs + (N2 * offset_idx)
        tl.store(
            scales_ptr_2 + scales_offs_2,
            scales_2,
            mask=block_col_offs < N2,
        )

    # Pass 2: FP8 cast — row loops for both tensors are merged
    for row_start_idx in range(group_row_start_idx, group_row_end_idx, BLOCK_SIZE_ITER):
        block_row_offs = (row_start_idx + tl.arange(0, BLOCK_SIZE_ITER)).to(tl.int64)
        row_mask = block_row_offs < group_row_end_idx

        if process_1:
            block_offs_1 = (
                block_row_offs[:, None] * stride_input_row_1
                + block_col_offs[None, :] * stride_input_col_1
            )
            mask_1 = row_mask[:, None] & (block_col_offs[None, :] < N1)
            data_1 = tl.load(input_ptr_1 + block_offs_1, mask=mask_1, other=0.0).to(
                input_dtype_1
            )
            fp8_1 = tl.clamp(
                data_1 * scales_1[None, :], min=fp8_dtype_min, max=fp8_dtype_max
            ).to(output_dtype)
            out_offs_1 = (
                block_row_offs[:, None] * stride_output_row_1
                + block_col_offs[None, :] * stride_output_col_1
            )
            tl.store(out_ptr_1 + out_offs_1, fp8_1, mask=mask_1)

        if process_2:
            block_offs_2 = (
                block_row_offs[:, None] * stride_input_row_2
                + block_col_offs[None, :] * stride_input_col_2
            )
            mask_2 = row_mask[:, None] & (block_col_offs[None, :] < N2)
            data_2 = tl.load(input_ptr_2 + block_offs_2, mask=mask_2, other=0.0).to(
                input_dtype_2
            )
            fp8_2 = tl.clamp(
                data_2 * scales_2[None, :], min=fp8_dtype_min, max=fp8_dtype_max
            ).to(output_dtype)
            out_offs_2 = (
                block_row_offs[:, None] * stride_output_row_2
                + block_col_offs[None, :] * stride_output_col_2
            )
            tl.store(out_ptr_2 + out_offs_2, fp8_2, mask=mask_2)


def triton_fp8_per_group_colwise_scales_dual(
    hp_tensor_1: torch.Tensor,
    hp_tensor_2: torch.Tensor,
    offsets: torch.Tensor,
    output_dtype: torch.dtype = torch.float8_e4m3fn,
    round_scales_to_power_of_2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantizes two tensors colwise (with jagged per-group scales) in a single
    kernel launch. Both tensors must share the same row count (K) and group
    offsets. Row iteration loops are merged so each row is visited once per
    pass instead of twice.

    Returns:
        - fp8 tensor for hp_tensor_1 (column-major)
        - colwise scales for hp_tensor_1
        - fp8 tensor for hp_tensor_2 (column-major)
        - colwise scales for hp_tensor_2
    """
    assert hp_tensor_1.ndim == 2, "hp_tensor_1 must be 2D"
    assert hp_tensor_2.ndim == 2, "hp_tensor_2 must be 2D"
    assert hp_tensor_1.shape[0] == hp_tensor_2.shape[0], (
        "hp_tensor_1 and hp_tensor_2 must have the same row count"
    )

    tl_input_dtype_1 = FP8_DTYPE_MAP[hp_tensor_1.dtype]
    tl_input_dtype_2 = FP8_DTYPE_MAP[hp_tensor_2.dtype]
    tl_output_dtype = FP8_DTYPE_MAP[output_dtype]

    fp8_dtype_min = torch.finfo(output_dtype).min
    fp8_dtype_max = torch.finfo(output_dtype).max

    k, n1 = hp_tensor_1.shape
    _, n2 = hp_tensor_2.shape
    n_groups = offsets.numel()

    # Column-major output buffers
    output_buffer_1 = torch.empty_like(
        hp_tensor_1, dtype=output_dtype, device=hp_tensor_1.device
    ).as_strided(hp_tensor_1.size(), (1, k))
    output_buffer_2 = torch.empty_like(
        hp_tensor_2, dtype=output_dtype, device=hp_tensor_2.device
    ).as_strided(hp_tensor_2.size(), (1, k))

    scales_buffer_1 = torch.empty(
        (n1 * n_groups), dtype=torch.float32, device=hp_tensor_1.device
    )
    scales_buffer_2 = torch.empty(
        (n2 * n_groups), dtype=torch.float32, device=hp_tensor_2.device
    )

    # Grid covers the larger of the two tensors' column blocks.
    # Blocks beyond one tensor's range only process the other tensor.
    grid = lambda meta: (  # noqa: E731
        max(triton.cdiv(n1, meta["BLOCK_SIZE"]), triton.cdiv(n2, meta["BLOCK_SIZE"])),
        n_groups,
    )
    _triton_fp8_per_group_colwise_scales_dual_kernel[grid](
        hp_tensor_1,
        output_buffer_1,
        scales_buffer_1,
        n1,
        hp_tensor_1.stride(0),
        hp_tensor_1.stride(1),
        output_buffer_1.stride(0),
        output_buffer_1.stride(1),
        hp_tensor_2,
        output_buffer_2,
        scales_buffer_2,
        n2,
        hp_tensor_2.stride(0),
        hp_tensor_2.stride(1),
        output_buffer_2.stride(0),
        output_buffer_2.stride(1),
        offsets,
        k,
        n_groups,
        fp8_dtype_min,
        fp8_dtype_max,
        tl_input_dtype_1,
        tl_input_dtype_2,
        tl_output_dtype,
        round_scales_to_power_of_2,
        EPS=EPS,
    )
    return output_buffer_1, scales_buffer_1, output_buffer_2, scales_buffer_2


def optimized_impl(
    *,
    hp_tensor_1: torch.Tensor,
    hp_tensor_2: torch.Tensor,
    offsets: torch.Tensor,
    output_dtype: torch.dtype = torch.float8_e4m3fn,
    round_scales_to_power_of_2: bool = False,
):
    """
    Quantize both operands of the wgrad grouped GEMM (grad_B = grad_output_t @ A)
    colwise to float8 using the shared jagged group offsets.
    """
    return triton_fp8_per_group_colwise_scales_dual(
        hp_tensor_1,
        hp_tensor_2,
        offsets,
        output_dtype,
        round_scales_to_power_of_2=round_scales_to_power_of_2,
    )
