# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the MoE + GPTQ/AWQ grouped GEMM benchmark."""
from dataclasses import dataclass
from typing import List, Tuple

import numpy
import torch


@dataclass
class Workload:
    name: str
    m: int
    n: int
    k: int
    e: int
    topk: int
    group_size: int
    has_zp: bool
    weight_bits: int


# Shapes from tests/kernels/test_moe.py::test_fused_moe_wn16 (m in [1, 32, 222],
# n in [128, 1024, 2048], k in [128, 1024], e in [8, 64], topk in [2, 6],
# group_size in [64, 128], has_zp in [True, False], weight_bits in [4, 8]).
FULL_WORKLOADS = [
    Workload("m1_n128_k1024_e8_t2_g128_zp_w4",
             m=1, n=128, k=1024, e=8, topk=2, group_size=128,
             has_zp=True, weight_bits=4),
    Workload("m1_n2048_k1024_e8_t2_g128_nozp_w4",
             m=1, n=2048, k=1024, e=8, topk=2, group_size=128,
             has_zp=False, weight_bits=4),
    Workload("m32_n1024_k1024_e8_t2_g128_zp_w4",
             m=32, n=1024, k=1024, e=8, topk=2, group_size=128,
             has_zp=True, weight_bits=4),
    Workload("m32_n1024_k1024_e8_t2_g64_nozp_w8",
             m=32, n=1024, k=1024, e=8, topk=2, group_size=64,
             has_zp=False, weight_bits=8),
    Workload("m222_n2048_k1024_e8_t2_g128_nozp_w4",
             m=222, n=2048, k=1024, e=8, topk=2, group_size=128,
             has_zp=False, weight_bits=4),
    Workload("m222_n1024_k1024_e64_t6_g128_zp_w4",
             m=222, n=1024, k=1024, e=64, topk=6, group_size=128,
             has_zp=True, weight_bits=4),
    Workload("m222_n1024_k1024_e64_t6_g128_nozp_w8",
             m=222, n=1024, k=1024, e=64, topk=6, group_size=128,
             has_zp=False, weight_bits=8),
]

QUICK_WORKLOADS = [
    Workload("m32_n1024_k1024_e8_t2_g128_zp_w4",
             m=32, n=1024, k=1024, e=8, topk=2, group_size=128,
             has_zp=True, weight_bits=4),
    Workload("m222_n1024_k1024_e64_t6_g128_nozp_w8",
             m=222, n=1024, k=1024, e=64, topk=6, group_size=128,
             has_zp=False, weight_bits=8),
]


GPTQ_MARLIN_TILE = 16


def _quant_bounds(num_bits: int, has_zp: bool) -> Tuple[int, int, int]:
    """(max_q_val, min_q_val, bias) of the vllm ScalarType used for this case.

    has_zp -> uintN (no bias); otherwise uintNbB with B = 2 ** (num_bits - 1).
    """
    max_q_val = (1 << num_bits) - 1
    if has_zp:
        return max_q_val, 0, 0
    bias = 1 << (num_bits - 1)
    return max_q_val - bias, 0 - bias, bias


def _quantize_weights(w: torch.Tensor, num_bits: int, group_size: int,
                      zero_points: bool):
    """Group-wise integer quantization of a (size_k, size_n) float matrix."""
    orig_device = w.device
    orig_type = w.dtype
    size_k, size_n = w.shape

    max_q_val, min_q_val, bias = _quant_bounds(num_bits, zero_points)
    unbiased_max = (1 << num_bits) - 1

    if group_size == -1:
        group_size = size_k

    if group_size < size_k:
        w = w.reshape((-1, group_size, size_n))
        w = w.permute(1, 0, 2)
        w = w.reshape((group_size, -1))

    max_val = torch.max(w, 0, keepdim=True).values
    min_val = torch.min(w, 0, keepdim=True).values

    maybe_w_zp = None
    if zero_points:
        w_s = (max_val - min_val).clamp(min=1e-5) / unbiased_max
        maybe_w_zp = torch.round(torch.abs(min_val / w_s)) \
            .clamp(min_q_val, max_q_val).int()
    else:
        w_s = torch.max(
            abs(max_val / (max_q_val if max_q_val != 0 else torch.inf)),
            abs(min_val / (min_q_val if min_q_val != 0 else torch.inf)))

    w_q = torch.round(w / w_s).int() + (maybe_w_zp if zero_points else 0)
    w_q = torch.clamp(w_q, min_q_val, max_q_val)

    w_ref = (w_q - (maybe_w_zp if zero_points else 0)).to(orig_type) * w_s

    if bias != 0:
        w_q += bias

    if group_size < size_k:

        def reshape_w(x):
            x = x.reshape((group_size, -1, size_n))
            x = x.permute(1, 0, 2)
            x = x.reshape((size_k, size_n)).contiguous()
            return x

        w_q = reshape_w(w_q)
        w_ref = reshape_w(w_ref)
    w_s = w_s.reshape((-1, size_n)).contiguous()

    if maybe_w_zp is not None:
        maybe_w_zp = maybe_w_zp.reshape((-1, size_n)).contiguous()
        maybe_w_zp = maybe_w_zp.to(device=orig_device)

    return (w_ref.to(device=orig_device), w_q.to(device=orig_device), w_s,
            maybe_w_zp)


def _get_pack_factor(num_bits: int) -> int:
    return 32 // num_bits


def _pack_cols(q_w: torch.Tensor, num_bits: int, size_k: int, size_n: int):
    pack_factor = _get_pack_factor(num_bits)
    orig_device = q_w.device
    q_w = q_w.cpu().numpy().astype(numpy.uint32)
    q_res = numpy.zeros((size_k, size_n // pack_factor), dtype=numpy.uint32)
    for i in range(pack_factor):
        q_res |= q_w[:, i::pack_factor] << num_bits * i
    q_res = torch.from_numpy(q_res.astype(numpy.int32)).to(orig_device)
    return q_res.contiguous()


def _get_scale_perms():
    scale_perm: List[int] = []
    for i in range(8):
        scale_perm.extend([i + 8 * j for j in range(8)])
    scale_perm_single: List[int] = []
    for i in range(4):
        scale_perm_single.extend(
            [2 * i + j for j in [0, 1, 8, 9, 16, 17, 24, 25]])
    return scale_perm, scale_perm_single


def _marlin_permute_scales(s: torch.Tensor, size_k: int, size_n: int,
                           group_size: int) -> torch.Tensor:
    scale_perm, scale_perm_single = _get_scale_perms()
    if group_size < size_k and group_size != -1:
        s = s.reshape((-1, len(scale_perm)))[:, scale_perm]
    else:
        s = s.reshape((-1, len(scale_perm_single)))[:, scale_perm_single]
    return s.reshape((-1, size_n)).contiguous()


def _marlin_zero_points(zp: torch.Tensor, size_k: int, size_n: int,
                        num_bits: int) -> torch.Tensor:
    scale_perm, _ = _get_scale_perms()
    zp = zp.reshape((-1, len(scale_perm)))[:, scale_perm]

    if num_bits == 4:
        interleave = numpy.array([0, 2, 4, 6, 1, 3, 5, 7])
    elif num_bits == 8:
        interleave = numpy.array([0, 2, 1, 3])
    else:
        raise ValueError("num_bits must be 4 or 8, got {}".format(num_bits))

    zp = zp.reshape((-1, len(interleave)))[:, interleave].ravel()
    zp = zp.reshape((-1, size_n)).contiguous()
    return _pack_cols(zp, num_bits, size_k, size_n)


def _get_weight_perm(num_bits: int) -> torch.Tensor:
    perm_list: List[int] = []
    for i in range(32):
        perm1: List[int] = []
        col = i // 4
        for block in [0, 1]:
            for row in [
                    2 * (i % 4),
                    2 * (i % 4) + 1,
                    2 * (i % 4 + 4),
                    2 * (i % 4 + 4) + 1,
            ]:
                perm1.append(16 * row + col + 8 * block)
        for j in range(4):
            perm_list.extend([p + 256 * j for p in perm1])

    perm = numpy.array(perm_list)

    if num_bits == 4:
        interleave = numpy.array([0, 2, 4, 6, 1, 3, 5, 7])
    elif num_bits == 8:
        interleave = numpy.array([0, 2, 1, 3])
    else:
        raise ValueError("num_bits must be 4 or 8, got {}".format(num_bits))

    perm = perm.reshape((-1, len(interleave)))[:, interleave].ravel()
    return torch.from_numpy(perm)


def _marlin_permute_weights(q_w, size_k, size_n, perm, tile=GPTQ_MARLIN_TILE):
    q_w = q_w.reshape((size_k // tile, tile, size_n // tile, tile))
    q_w = q_w.permute((0, 2, 1, 3))
    q_w = q_w.reshape((size_k // tile, size_n * tile))
    q_w = q_w.reshape((-1, perm.numel()))[:, perm].reshape(q_w.shape)
    return q_w


def _marlin_weights(q_w, size_k, size_n, num_bits, perm):
    q_w = _marlin_permute_weights(q_w, size_k, size_n, perm)

    pack_factor = _get_pack_factor(num_bits)
    orig_device = q_w.device
    q_w = q_w.cpu().numpy().astype(numpy.uint32)

    q_packed = numpy.zeros((q_w.shape[0], q_w.shape[1] // pack_factor),
                           dtype=numpy.uint32)
    for i in range(pack_factor):
        q_packed |= q_w[:, i::pack_factor] << num_bits * i

    return torch.from_numpy(q_packed.astype(numpy.int32)).to(orig_device)


def _fused_topk(gating_output: torch.Tensor, topk: int):
    """Reference topk_softmax: softmax over experts then top-k."""
    scores = torch.softmax(gating_output.float(), dim=-1)
    topk_weights, topk_ids = torch.topk(scores, topk, dim=-1)
    return topk_weights.contiguous(), topk_ids.to(torch.int32).contiguous()


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    m, n, k = workload.m, workload.n, workload.k
    e, topk = workload.e, workload.topk
    group_size = workload.group_size
    has_zp = workload.has_zp
    num_bits = workload.weight_bits

    dtype = torch.float16

    # Same construction as tests/kernels/test_moe.py::test_fused_moe_wn16.
    a = torch.randn((m, k), device=device, dtype=dtype) / 10
    w1 = torch.randn((e, 2 * n, k), device=device, dtype=dtype) / 10
    w2 = torch.randn((e, k, n), device=device, dtype=dtype) / 10
    score = torch.randn((m, e), device=device, dtype=dtype)

    pack_factor = 2 if num_bits == 4 else 1

    # wna16 (triton) layout: uint8, K packed along the last dim for int4.
    w1_qweight = torch.empty((e, 2 * n, k // pack_factor),
                             device=device, dtype=torch.uint8)
    w2_qweight = torch.empty((e, k, n // pack_factor),
                             device=device, dtype=torch.uint8)
    w1_scales = torch.empty((e, 2 * n, k // group_size),
                            device=device, dtype=dtype)
    w2_scales = torch.empty((e, k, n // group_size),
                            device=device, dtype=dtype)
    w1_qzeros = torch.empty((e, 2 * n // pack_factor, k // group_size),
                            device=device, dtype=torch.uint8)
    w2_qzeros = torch.empty((e, k // pack_factor, n // group_size),
                            device=device, dtype=torch.uint8)

    # Marlin layout: int32 tiles, scales/zero-points permuted per expert.
    marlin_pack_factor = _get_pack_factor(num_bits)
    weight_perm = _get_weight_perm(num_bits)
    w1_marlin_q = torch.empty((e, k // GPTQ_MARLIN_TILE,
                               2 * n * GPTQ_MARLIN_TILE // marlin_pack_factor),
                              device=device, dtype=torch.int32)
    w2_marlin_q = torch.empty((e, n // GPTQ_MARLIN_TILE,
                               k * GPTQ_MARLIN_TILE // marlin_pack_factor),
                              device=device, dtype=torch.int32)
    w1_marlin_s = torch.empty((e, k // group_size, 2 * n),
                              device=device, dtype=dtype)
    w2_marlin_s = torch.empty((e, n // group_size, k),
                              device=device, dtype=dtype)
    w1_marlin_zp = torch.empty(
        (e, k // group_size, 2 * n // marlin_pack_factor),
        device=device, dtype=torch.int32)
    w2_marlin_zp = torch.empty((e, n // group_size, k // marlin_pack_factor),
                               device=device, dtype=torch.int32)

    for i in range(e * 2):
        expert_id = i % e
        first = i // e == 0
        if first:
            w = w1
            w_qweight, w_scales, w_qzeros = w1_qweight, w1_scales, w1_qzeros
            mq, ms, mzp = w1_marlin_q, w1_marlin_s, w1_marlin_zp
            size_k, size_n = k, 2 * n
        else:
            w = w2
            w_qweight, w_scales, w_qzeros = w2_qweight, w2_scales, w2_qzeros
            mq, ms, mzp = w2_marlin_q, w2_marlin_s, w2_marlin_zp
            size_k, size_n = n, k

        # w[expert_id] is (size_n, size_k); quantize the (size_k, size_n) view.
        w_kn = w[expert_id].T
        _, q_w, s, zp = _quantize_weights(w_kn, num_bits, group_size, has_zp)

        # --- marlin layout (from the same q_w / s / zp) ---
        mq[expert_id] = _marlin_weights(q_w, size_k, size_n, num_bits,
                                        weight_perm)
        ms[expert_id] = _marlin_permute_scales(s, size_k, size_n, group_size)
        if has_zp:
            mzp[expert_id] = _marlin_zero_points(zp, size_k // group_size,
                                                 size_n, num_bits)

        # --- wna16 layout ---
        qweight = q_w.T.contiguous().to(torch.uint8)
        scales = s.T
        if has_zp:
            qzeros = zp.T.contiguous().to(torch.uint8)
        if num_bits == 4:
            qweight = qweight[:, 1::2] * 16 + qweight[:, ::2]
            if has_zp:
                qzeros = qzeros[1::2, :] * 16 + qzeros[::2, :]

        w_qweight[expert_id] = qweight
        w_scales[expert_id] = scales
        if has_zp:
            w_qzeros[expert_id] = qzeros

    topk_weights, topk_ids = _fused_topk(score, topk)

    return {
        "hidden_states": a,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "w1_qweight": w1_qweight,
        "w2_qweight": w2_qweight,
        "w1_scales": w1_scales,
        "w2_scales": w2_scales,
        "w1_qzeros": w1_qzeros if has_zp else None,
        "w2_qzeros": w2_qzeros if has_zp else None,
        "w1_marlin_qweight": w1_marlin_q,
        "w2_marlin_qweight": w2_marlin_q,
        "w1_marlin_scales": w1_marlin_s,
        "w2_marlin_scales": w2_marlin_s,
        "w1_marlin_qzeros": w1_marlin_zp if has_zp else None,
        "w2_marlin_qzeros": w2_marlin_zp if has_zp else None,
        "num_bits": num_bits,
        "group_size": group_size,
    }
