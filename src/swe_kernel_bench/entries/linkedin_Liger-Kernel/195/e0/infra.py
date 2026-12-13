# Upstream legal notices.
# Copyright 2024 LinkedIn Corporation
# All Rights Reserved.
# Redistribution and use in source and binary forms, with or
# without modification, are permitted provided that the following
# conditions are met:
# 1. Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above
# copyright notice, this list of conditions and the following
# disclaimer in the documentation and/or other materials provided
# with the distribution.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# End upstream legal notices.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    seq_len: int
    size: int          # packed rows of B; unpacked K == size * 4
    out_features: int  # N


# Shapes come from the parametrization of
# test/transformers/test_mm_int8int2.py::test_kernel_correctness:
#   size in {512, 1024, 2048}, batch_size in {1, 2, 3, 8},
#   seq_len in {1, 7, 16, 2048}, out_features in {1024, 2048, 4096, 10000}.
FULL_WORKLOADS = [
    Workload("b1_s1_size512_out1024", batch_size=1, seq_len=1, size=512, out_features=1024),
    Workload("b2_s7_size512_out2048", batch_size=2, seq_len=7, size=512, out_features=2048),
    Workload("b3_s16_size1024_out4096", batch_size=3, seq_len=16, size=1024, out_features=4096),
    Workload("b8_s16_size1024_out10000", batch_size=8, seq_len=16, size=1024, out_features=10000),
    Workload("b1_s2048_size2048_out4096", batch_size=1, seq_len=2048, size=2048, out_features=4096),
    Workload("b2_s2048_size2048_out10000", batch_size=2, seq_len=2048, size=2048, out_features=10000),
]

QUICK_WORKLOADS = [
    Workload("b1_s1_size512_out1024", batch_size=1, seq_len=1, size=512, out_features=1024),
    Workload("b3_s16_size1024_out4096", batch_size=3, seq_len=16, size=1024, out_features=4096),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Mirrors the tensor construction in the PR's own correctness test:
    #   ht = torch.randint(-127, 127, (batch_size, seq_len, size * 4), dtype=torch.int8)
    #   u  = torch.randint(0, 255, (out_features, size), dtype=torch.uint8)
    # The test then flattens ht to 2-D and passes u.T.contiguous() as the packed
    # weight matrix, so the kernel sees a: (M, K) int8 and b: (K // 4, N) uint8.
    ht = torch.randint(
        -127,
        127,
        (workload.batch_size, workload.seq_len, workload.size * 4),
        device=device,
        dtype=torch.int8,
    )
    u = torch.randint(
        0,
        255,
        (workload.out_features, workload.size),
        device=device,
        dtype=torch.uint8,
    )

    B, M, N = ht.size()
    a = ht.view(B * M, N).contiguous()
    b = u.T.contiguous()

    return {"a": a, "b": b}
