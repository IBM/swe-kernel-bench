# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2025–2026 Lightricks Ltd.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: LicenseRef-LTX-2
#
# End upstream legal notices.

"""NVFP4 packed weight -> dense high-precision matrix (PyTorch eager)."""

import torch

_E2M1_VALUES = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _pad_up(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


def source_impl(
    *,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    target_dtype: torch.dtype = torch.bfloat16,
    sf_vec_size: int = 16,
) -> torch.Tensor:
    """Dequantize NVFP4 packed weight (uint8) back to ``target_dtype``.

    Unpacks the FP4 nibbles via E2M1 lookup and applies per-block + global
    scales. ``weight_scale`` holds the per-block FP8 (e4m3) scales in linear
    layout, either flat or already shaped ``[pad_rows, pad_cols]``.
    """
    out_features, k_packed = packed_weight.shape
    in_features = k_packed * 2
    scale_cols = in_features // sf_vec_size
    padded_rows = _pad_up(out_features, 128)
    padded_cols = _pad_up(scale_cols, 4)

    linear_scale = weight_scale.reshape(padded_rows, padded_cols)

    scale_fp32 = (linear_scale[:out_features, :scale_cols].view(
        torch.float8_e4m3fn).to(torch.float32))

    device = packed_weight.device
    high = (packed_weight >> 4) & 0x0F
    low = packed_weight & 0x0F
    idx = torch.empty(out_features,
                      in_features,
                      dtype=torch.long,
                      device=device)
    idx[..., 0::2] = low.long()
    idx[..., 1::2] = high.long()

    e2m1_table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=device)
    vals = e2m1_table[idx]

    scale_real = (scale_fp32 * weight_scale_2.float().reshape(())).view(
        out_features, scale_cols, 1)
    vals = vals.view(out_features, scale_cols, sf_vec_size) * scale_real
    return vals.view(out_features, in_features).to(target_dtype)
