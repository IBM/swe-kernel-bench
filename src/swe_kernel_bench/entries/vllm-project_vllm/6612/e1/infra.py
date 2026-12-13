# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for AWQ -> Marlin weight repacking.

Shapes follow ``test_awq_marlin_repack`` in tests/kernels/test_marlin_gemm.py:
``size_k = k_chunk * k_factor`` and ``size_n = n_chunk * n_factor`` with
``MARLIN_K_CHUNKS = [128]``, ``MARLIN_N_CHUNKS = [64, 128, 256]`` and the k/n
components of ``MNK_FACTORS``.  ``num_bits`` is drawn from
``MARLIN_SUPPORTED_NUM_BITS = [4, 8]`` and ``group_size`` from
``MARLIN_SUPPORTED_GROUP_SIZES``.
"""
from dataclasses import dataclass

import numpy
import torch


@dataclass
class Workload:
    name: str
    size_k: int
    size_n: int
    num_bits: int
    group_size: int


# k_chunk=128, n_chunk in {64, 128, 256}; (k_factor, n_factor) from MNK_FACTORS.
FULL_WORKLOADS = [
    # (1, 1, 1) -> k_factor=1, n_factor=1
    Workload("k128_n64_b4", size_k=128, size_n=64, num_bits=4, group_size=128),
    Workload("k128_n64_b8", size_k=128, size_n=64, num_bits=8, group_size=128),
    # (1, 4, 8) -> k_factor=8, n_factor=4
    Workload("k1024_n256_b4", size_k=1024, size_n=256, num_bits=4,
             group_size=128),
    Workload("k1024_n256_b8", size_k=1024, size_n=256, num_bits=8,
             group_size=128),
    # (1, 7, 5) -> k_factor=5, n_factor=7, n_chunk=128
    Workload("k640_n896_b4", size_k=640, size_n=896, num_bits=4,
             group_size=64),
    # (13, 17, 67) -> k_factor=67, n_factor=17 with n_chunk=64
    Workload("k8576_n1088_b4", size_k=8576, size_n=1088, num_bits=4,
             group_size=128),
    Workload("k8576_n1088_b8", size_k=8576, size_n=1088, num_bits=8,
             group_size=128),
    # (26, 37, 13) -> k_factor=13, n_factor=37 with n_chunk=256
    Workload("k1664_n9472_b4", size_k=1664, size_n=9472, num_bits=4,
             group_size=128),
    # (67, 13, 11) -> k_factor=11, n_factor=13 with n_chunk=256
    Workload("k1408_n3328_b4", size_k=1408, size_n=3328, num_bits=4,
             group_size=32),
]

QUICK_WORKLOADS = [
    Workload("k128_n64_b4", size_k=128, size_n=64, num_bits=4, group_size=128),
    Workload("k1024_n256_b8", size_k=1024, size_n=256, num_bits=8,
             group_size=128),
]


def _quantize_weights_with_zp(w: torch.Tensor, num_bits: int, group_size: int):
    """Asymmetric (zero-point) quantization, as used by the AWQ repack test."""
    orig_device = w.device
    size_k, size_n = w.shape

    if group_size == -1:
        group_size = size_k

    max_q_val = 2**num_bits - 1
    min_q_val = 0

    if group_size < size_k:
        w = w.reshape((-1, group_size, size_n))
        w = w.permute(1, 0, 2)
        w = w.reshape((group_size, -1))

    max = torch.max(w, 0, keepdim=True)[0]
    min = torch.min(w, 0, keepdim=True)[0]
    s = (max - min).clamp(min=1e-5) / max_q_val

    zp = (-torch.round(min / s)).clamp(min_q_val, max_q_val).int()

    q_w = torch.round(w / s).int() + zp
    q_w = torch.clamp(q_w, min_q_val, max_q_val)

    if group_size < size_k:

        def reshape_w(x):
            x = x.reshape((group_size, -1, size_n))
            x = x.permute(1, 0, 2)
            x = x.reshape((size_k, size_n)).contiguous()
            return x

        q_w = reshape_w(q_w)

    return q_w.to(device=orig_device)


def _pack_cols(q_w: torch.Tensor, num_bits: int, size_k: int, size_n: int):
    pack_factor = 32 // num_bits
    orig_device = q_w.device

    q_w_np = q_w.cpu().numpy().astype(numpy.uint32)
    q_res = numpy.zeros((size_k, size_n // pack_factor), dtype=numpy.uint32)
    for i in range(pack_factor):
        q_res |= q_w_np[:, i::pack_factor] << num_bits * i

    return torch.from_numpy(q_res.astype(numpy.int32)).to(
        orig_device).contiguous()


def _awq_pack(q_w: torch.Tensor, num_bits: int, size_k: int, size_n: int):
    """Interleave the column dim (for the dequantize code) and pack to int32."""
    if num_bits == 4:
        interleave = numpy.array([0, 2, 4, 6, 1, 3, 5, 7])
    elif num_bits == 8:
        interleave = numpy.array([0, 2, 1, 3])
    else:
        raise ValueError(f"num_bits must be 4 or 8, got {num_bits}")

    q_w = q_w.reshape((-1, len(interleave)))[:, interleave].ravel()
    q_w = q_w.reshape((-1, size_n)).contiguous()

    return _pack_cols(q_w, num_bits, size_k, size_n)


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    size_k = workload.size_k
    size_n = workload.size_n
    num_bits = workload.num_bits

    group_size = workload.group_size
    if group_size == -1:
        group_size = size_k

    # rand_data((size_k, size_n)) -> torch.randn in float16 on cuda
    b_weight = torch.randn((size_k, size_n), dtype=torch.float16,
                           device=device)

    q_w = _quantize_weights_with_zp(b_weight, num_bits, group_size)

    # Pack to AWQ format -- this is the kernel's input.
    q_w_awq = _awq_pack(q_w, num_bits, size_k, size_n)

    return {
        "b_q_weight": q_w_awq,
        "size_k": size_k,
        "size_n": size_n,
        "num_bits": num_bits,
    }
