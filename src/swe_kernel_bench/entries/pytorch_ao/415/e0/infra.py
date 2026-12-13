# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# End upstream legal notices.

"""Workloads for the tensor-core-tiled int4 dequantization kernel (pytorch/ao#415)."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    N: int
    K: int
    inner_k_tiles: int
    group_size: int


# Shapes / inner_k_tiles / group sizes from test/test_ops.py (SHAPES, INNERKTILES,
# QGROUP_SIZES) of the PR.
FULL_WORKLOADS = [
    Workload("N4096_K4096_ikt8_g128", N=4096, K=4096, inner_k_tiles=8, group_size=128),
    Workload("N4096_K4096_ikt2_g32", N=4096, K=4096, inner_k_tiles=2, group_size=32),
    Workload("N4096_K11008_ikt4_g64", N=4096, K=11008, inner_k_tiles=4, group_size=64),
    Workload("N11008_K4096_ikt8_g256", N=11008, K=4096, inner_k_tiles=8, group_size=256),
    Workload("N4096_K14336_ikt8_g128", N=4096, K=14336, inner_k_tiles=8, group_size=128),
    Workload("N14336_K4096_ikt4_g128", N=14336, K=4096, inner_k_tiles=4, group_size=128),
]

QUICK_WORKLOADS = [
    Workload("N4096_K4096_ikt8_g128", N=4096, K=4096, inner_k_tiles=8, group_size=128),
    Workload("N4096_K4096_ikt2_g32", N=4096, K=4096, inner_k_tiles=2, group_size=32),
]


def _get_groupwise_affine_qparams(w, n_bit=4, groupsize=128, dtype=torch.bfloat16):
    # torchao.quantization.utils.get_groupwise_affine_qparams -> choose_qparams_affine
    # with MappingType.ASYMMETRIC, preserve_zero=False, ZeroPointDomain.FLOAT, eps=1e-6
    assert w.dim() == 2 and w.shape[-1] % groupsize == 0
    quant_min, quant_max = 0, 2**n_bit - 1
    to_quant = w.reshape(w.shape[0], -1, groupsize)
    min_val = torch.amin(to_quant, dim=2, keepdim=False)
    max_val = torch.amax(to_quant, dim=2, keepdim=False)
    scale = (max_val - min_val) / float(quant_max - quant_min)
    mid_point = (quant_max + quant_min + 1) / 2
    # _choose_qparams_affine@pr-415:445-456 derives zero_point from the *unclamped*
    # scale and applies `scale = torch.clamp(scale, min=eps)` afterwards; that order
    # is reproduced here. (Later torchao revisions clamp first - the two differ only
    # for a group whose values span less than eps, which randn inputs never produce.)
    zero_point = min_val + scale * mid_point
    scale = torch.clamp(scale, min=1e-6)
    return (
        scale.to(dtype=dtype).reshape(w.shape[0], -1),
        zero_point.to(dtype=dtype).reshape(w.shape[0], -1),
    )


def _groupwise_affine_quantize_tensor_from_qparams(w, scales, zeros, n_bit=4, groupsize=128):
    # torchao.quantization.utils.groupwise_affine_quantize_tensor_from_qparams ->
    # quantize_affine with zero_point_domain=ZeroPointDomain.FLOAT
    quant_min, quant_max = 0, 2**n_bit - 1
    to_quant = w.reshape(w.shape[0], -1, groupsize)
    s = scales.reshape(scales.shape[0], -1, 1)
    z = zeros.reshape(zeros.shape[0], -1, 1)
    mid_point = (quant_max + quant_min + 1) / 2
    min_val = z - s * mid_point
    q = torch.clamp(torch.round((to_quant - min_val) / s), quant_min, quant_max).to(
        torch.int32
    )
    return q.reshape(w.shape)


def _pack_tinygemm_scales_and_zeros(scales, zeros):
    # torchao.quantization.utils.pack_tinygemm_scales_and_zeros
    return (
        torch.cat(
            [
                scales.reshape(scales.size(0), scales.size(1), 1),
                zeros.reshape(zeros.size(0), zeros.size(1), 1),
            ],
            2,
        )
        .transpose(0, 1)
        .contiguous()
    )


def _pack_to_tensor_core_tiled_layout(q, inner_k_tiles):
    # torch.ops.aten._convert_weight_to_int4pack expects the u4 weight packed two
    # nibbles per byte: byte[n][j] = (q[n][2j] << 4) | q[n][2j + 1]
    q_u8 = q.to(torch.uint8)
    packed_u8 = ((q_u8[:, ::2] << 4) | q_u8[:, 1::2]).contiguous()
    return torch.ops.aten._convert_weight_to_int4pack(packed_u8, inner_k_tiles)


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    n, k = workload.N, workload.K
    group_size = workload.group_size
    dtype = torch.bfloat16

    # Same construction as
    # test_dequantize_tensor_core_tiled_layout_correctness_unpack_and_dequant
    t = torch.randn(n, k, dtype=dtype, device=device)
    scales, zeros = _get_groupwise_affine_qparams(
        t, n_bit=4, groupsize=group_size, dtype=dtype
    )
    q = _groupwise_affine_quantize_tensor_from_qparams(
        t, scales, zeros, n_bit=4, groupsize=group_size
    )
    packed_w = _pack_to_tensor_core_tiled_layout(q, workload.inner_k_tiles)
    scales_and_zeros = _pack_tinygemm_scales_and_zeros(scales, zeros)

    return {
        "packed_w": packed_w,
        "scales_and_zeros": scales_and_zeros,
        "group_size": group_size,
        "inner_k_tiles": workload.inner_k_tiles,
    }
