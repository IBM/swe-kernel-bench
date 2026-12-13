# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

from dataclasses import dataclass

import torch

PACK_FACTOR = 8  # 8 4-bit values packed per int32


@dataclass
class Workload:
    name: str
    k: int  # logical k (rows of the unpacked int4 weight)
    n: int  # columns


# (k, n) taken from the (M, N, K) shapes exercised by
# tests/kernels/quantization/test_cutlass_w4a8.py::MNK_SHAPES, which builds a
# (k, n) int4 weight for every shape; these are the distinct (K, N) pairs there.
FULL_WORKLOADS = [
    Workload("k128_n128", k=128, n=128),
    Workload("k1024_n512", k=1024, n=512),
    Workload("k4096_n128", k=4096, n=128),
    Workload("k4096_n4096", k=4096, n=4096),
    Workload("k4096_n8192", k=4096, n=8192),
    Workload("k8192_n4096", k=8192, n=4096),
    Workload("k28672_n8192", k=28672, n=8192),
]

QUICK_WORKLOADS = [
    Workload("k128_n128", k=128, n=128),
    Workload("k4096_n4096", k=4096, n=4096),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    k, n = workload.k, workload.n
    assert k % PACK_FACTOR == 0

    # Mirrors cutlass_quantize_and_pack in the W4A8 test: int4 weights are
    # masked to 4 bits (`w_q & 0x0F`, so nibbles span the full 0..15 range),
    # packed 8-per-int32 along k by pack_rows, then made column major.
    nibbles = torch.randint(0, 16, (k, n), device=device, dtype=torch.int32)

    packed = torch.zeros((k // PACK_FACTOR, n), device=device, dtype=torch.int32)
    for i in range(PACK_FACTOR):
        packed |= nibbles[i::PACK_FACTOR, :] << (4 * i)

    # `w_q.t().contiguous().t()` -- column major, as handed to the op
    packed = packed.t().contiguous().t()

    return {"B": packed}
