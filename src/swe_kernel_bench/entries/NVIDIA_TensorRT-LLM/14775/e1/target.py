# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# End upstream legal notices.

"""NVFP4 packed weight -> dense high-precision matrix (2D Triton kernel)."""

import torch
import triton  # type: ignore[import]
import triton.language as tl  # type: ignore[import]

# E2M1 codebook (signed-magnitude nibble layout). Index 0b1000 nominally
# encodes "-0" and is treated as 0.0. Kept as a Python list so we can build
# the device tensor lazily on first use.
_E2M1_CODEBOOK = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]  # yapf: disable

# Per-device cache so we don't reallocate the table on every call.
_E2M1_CODEBOOK_CACHE: "dict[torch.device, torch.Tensor]" = {}


def _get_e2m1_codebook(device: torch.device) -> torch.Tensor:
    table = _E2M1_CODEBOOK_CACHE.get(device)
    if table is None:
        table = torch.tensor(_E2M1_CODEBOOK, dtype=torch.float32, device=device)
        _E2M1_CODEBOOK_CACHE[device] = table
    return table


def pad_up(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


@triton.jit
def _dequant_nvfp4_linear_kernel(
    # Inputs
    packed_weight_ptr,
    scale_ptr,
    weight_scale_2_ptr,  # pointer to one fp32 scalar (per-tensor)
    e2m1_table_ptr,
    # Output
    out_ptr,
    # Strides (in elements)
    pw_stride_n,
    sc_stride_n,
    out_stride_n,
    # Shapes (runtime)
    N,
    K,
    # Compile-time
    SF_VEC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Per-block dequant of one tile of a single 2D weight matrix.

    Dedicated 2D path for ``NVFP4LinearMethod``-style weights (one matrix,
    one per-tensor scale, no expert dim or active mask).
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    n_mask = n_offs < N
    k_mask = k_offs < K
    full_mask = n_mask[:, None] & k_mask[None, :]

    # ---- Load packed FP4 bytes ----
    packed_idx = k_offs // 2
    nibble_shift = (k_offs % 2) * 4
    w_offs = n_offs[:, None] * pw_stride_n + packed_idx[None, :]
    packed = tl.load(packed_weight_ptr + w_offs, mask=full_mask,
                     other=0).to(tl.int32)
    nibble = (packed >> nibble_shift[None, :]) & 0xF

    # ---- E2M1 codebook gather ----
    val = tl.load(e2m1_table_ptr + nibble)

    # ---- Per-block FP8 (e4m3) scale ----
    sf_idx = k_offs // SF_VEC
    s_offs = n_offs[:, None] * sc_stride_n + sf_idx[None, :]
    scale_byte = tl.load(scale_ptr + s_offs, mask=full_mask, other=0)
    scale_fp = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)

    # ---- Per-tensor scale (single scalar, broadcast to the tile) ----
    s2 = tl.load(weight_scale_2_ptr)

    out_val = val * scale_fp * s2
    o_offs = n_offs[:, None] * out_stride_n + k_offs[None, :]
    tl.store(out_ptr + o_offs,
             out_val.to(out_ptr.dtype.element_ty),
             mask=full_mask)


def optimized_impl(
    *,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    target_dtype: torch.dtype = torch.bfloat16,
    sf_vec_size: int = 16,
) -> torch.Tensor:
    """2D (Linear) NVFP4 dequant via a dedicated Triton kernel.

    Args:
        packed_weight: ``[N, K_packed]`` uint8 -- FP4 nibbles, two per byte.
        weight_scale: per-block FP8 (e4m3) scale in **linear** (un-swizzled)
            layout. Accepted as either a flat 1-D buffer of length
            ``pad_up(N, 128) * pad_up(K/sf, 4)`` (what
            ``NVFP4LinearMethod.create_weights`` allocates), or a 2-D buffer of
            shape ``[pad_rows, pad_cols]``.
        weight_scale_2: per-tensor FP32 scale (any shape with a single
            element; only ``data_ptr()`` is consumed by the kernel).
        target_dtype: BF16 or FP16.
        sf_vec_size: NVFP4 per-block size (16).

    Returns:
        ``[N, K]`` in ``target_dtype``.
    """
    # Triton tile shape; ``block_k`` must be a multiple of ``sf_vec_size``.
    block_n, block_k = 32, 64

    assert packed_weight.dim() == 2, "packed_weight must be 2D [N, K/2]"
    assert sf_vec_size == 16, "NVFP4 fixed at 16-element blocks"
    assert block_k % sf_vec_size == 0, (
        f"block_k={block_k} must be a multiple of sf_vec_size={sf_vec_size}")

    N, K_packed = packed_weight.shape
    K = K_packed * 2
    device = packed_weight.device

    # Reshape (possibly flat) scale to its 2D [pad_rows, pad_cols] form so
    # the kernel can use ``scale.stride(0)`` directly.
    if weight_scale.dim() == 1:
        pad_rows = pad_up(N, 128)
        pad_cols = pad_up(K // sf_vec_size, 4)
        weight_scale = weight_scale.view(pad_rows, pad_cols)
    elif weight_scale.dim() != 2:
        raise ValueError(
            f"weight_scale must be 1D or 2D, got shape {tuple(weight_scale.shape)}"
        )

    out = torch.empty(N, K, dtype=target_dtype, device=device)
    e2m1_table = _get_e2m1_codebook(device)

    # The kernel reads the per-tensor scale via a single pointer load; flatten
    # to ensure a contiguous, 1-D-addressable buffer regardless of caller shape.
    weight_scale_2 = weight_scale_2.reshape(-1)

    grid = (triton.cdiv(N, block_n), triton.cdiv(K, block_k))
    _dequant_nvfp4_linear_kernel[grid](
        packed_weight,
        weight_scale,
        weight_scale_2,
        e2m1_table,
        out,
        packed_weight.stride(0),
        weight_scale.stride(0),
        out.stride(0),
        N,
        K,
        SF_VEC=sf_vec_size,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    return out
