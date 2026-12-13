# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# End upstream legal notices.

"""Workloads for NVFP4 2D (Linear) weight dequantization.

Shapes are the ``(OUTPUT_SIZE, HIDDEN_SIZE)`` NVFP4 weight shapes used by the
in-tree unit test of the NVFP4 ``Linear`` path,
``tests/unittest/_torch/thop/parallel/test_fp4_linear.py`` -- the same
``Linear``/``NVFP4LinearMethod`` weights whose dequant this kernel performs.
The test builds ``w = torch.randn((OUTPUT_SIZE, HIDDEN_SIZE))``, quantizes it
with ``fp4_quantize(w, w_sf_global, 16, False)``, un-swizzles the per-block
scale with ``block_scale_interleave_reverse(w_sf_block.view(pad_up(OUTPUT_SIZE,
128), -1))`` and loads ``weight_scale_2 = 1.0 / w_sf_global`` (i.e.
``amax_weight / (448 * 6)``), which is exactly the tensor set below.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    N: int          # out_features (OUTPUT_SIZE)
    K: int          # in_features  (HIDDEN_SIZE), divisible by sf_vec_size
    sf_vec_size: int = 16
    target_dtype: torch.dtype = torch.bfloat16


def _pad_up(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


FULL_WORKLOADS = [
    # test_fp4_linear mnk=(1|4, 192, 128): tiny weight, N=192 -> pad_up(N,128)=256
    Workload("N192_K128", N=192, K=128),
    # test_nvfp4_gemm_unified_all_tactics "Wide N: N >> K" mnk=(128, 16384, 128)
    Workload("N16384_K128", N=16384, K=128),
    # test_fp4_linear_cuda_core mnk=(8, 2112, 7168): N=2112 -> pad_up(N,128)=2176
    Workload("N2112_K7168", N=2112, K=7168),
    # test_nvfp4_gemm_unified_all_tactics "Batch=128, Square 4K"
    Workload("N4096_K4096", N=4096, K=4096),
    # test_nvfp4_gemm_unified_all_tactics "Batch=128, Square 8K"
    Workload("N8192_K8192", N=8192, K=8192),
    # test_fp4_linear mnk=(8|128, 7168, 16384): "Batch=128, Large K/N"
    Workload("N7168_K16384", N=7168, K=16384),
]

QUICK_WORKLOADS = [
    Workload("N192_K128", N=192, K=128),
    Workload("N2112_K7168", N=2112, K=7168),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    """Build a packed NVFP4 weight exactly as ``NVFP4LinearMethod`` stores it.

    * ``packed_weight``: ``[N, K/2]`` uint8, two E2M1 nibbles per byte, so every
      byte is a uniformly random value in ``[0, 256)``.
    * ``weight_scale``: flat 1-D uint8 buffer of length
      ``pad_up(N, 128) * pad_up(K/sf_vec_size, 4)`` holding per-block FP8-e4m3
      scales in linear (un-swizzled) layout, matching what the unit test loads
      via ``block_scale_interleave_reverse``. FP8 bytes are drawn from the
      positive-finite e4m3 range so no NaN (0x7F) or negative code appears,
      matching scales produced by ``fp4_quantize``.
    * ``weight_scale_2``: ``[1]`` FP32 per-tensor scale, ``amax_weight/(448*6)``
      (i.e. ``1.0 / w_sf_global`` in the unit test), a small positive scalar.
    """
    N, K, sf = workload.N, workload.K, workload.sf_vec_size

    packed_weight = torch.randint(0,
                                  256, (N, K // 2),
                                  dtype=torch.uint8,
                                  device=device)

    pad_rows = _pad_up(N, 128)
    pad_cols = _pad_up(K // sf, 4)
    # e4m3 bytes 0x01..0x7E are the finite positive codes (0x7F is NaN).
    weight_scale = torch.randint(0x01,
                                 0x7F, (pad_rows * pad_cols, ),
                                 dtype=torch.uint8,
                                 device=device)
    # Keep the exponent moderate so the dequantized values stay in bf16 range.
    weight_scale = (weight_scale & 0x0F) | 0x38

    # w_sf_global = (448 * 6) / w.abs().max(); the checkpoint stores its
    # reciprocal, amax_weight / (448 * 6).
    amax_weight = torch.rand(1, device=device, dtype=torch.float32) * 4.0 + 1.0
    weight_scale_2 = amax_weight / (448.0 * 6.0)

    return {
        "packed_weight": packed_weight,
        "weight_scale": weight_scale,
        "weight_scale_2": weight_scale_2,
        "target_dtype": workload.target_dtype,
        "sf_vec_size": sf,
    }
