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

"""Workloads for the KL divergence backward kernel."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    BT: int
    V: int
    dtype: torch.dtype
    reduction: str
    log_target: bool


# BT = B * T = 8 * 512 = 4096 with V swept over 2**12 .. 2**17 is the PR's own
# kl_div benchmark configuration (fp32, reduction="batchmean"). BT = 16441 with
# V = 1271 is the "weird shape" (41, 401, 1271) from the correctness test, and
# BT = 4096 / V = 32000 is its other shape (1, 4096, 32000). The dtype and
# reduction variations come from the test's parametrizations.
FULL_WORKLOADS = [
    Workload("BT4096_V4096_fp32_batchmean", BT=4096, V=4096, dtype=torch.float32, reduction="batchmean", log_target=False),
    Workload("BT4096_V16384_fp32_batchmean", BT=4096, V=16384, dtype=torch.float32, reduction="batchmean", log_target=False),
    Workload("BT4096_V65536_fp32_batchmean", BT=4096, V=65536, dtype=torch.float32, reduction="batchmean", log_target=False),
    Workload("BT4096_V131072_fp32_batchmean", BT=4096, V=131072, dtype=torch.float32, reduction="batchmean", log_target=False),
    Workload("BT4096_V32000_fp32_batchmean", BT=4096, V=32000, dtype=torch.float32, reduction="batchmean", log_target=False),
    Workload("BT4096_V32000_fp32_batchmean_logtarget", BT=4096, V=32000, dtype=torch.float32, reduction="batchmean", log_target=True),
    Workload("BT4096_V32000_fp32_mean", BT=4096, V=32000, dtype=torch.float32, reduction="mean", log_target=False),
    Workload("BT4096_V32000_fp32_sum", BT=4096, V=32000, dtype=torch.float32, reduction="sum", log_target=False),
    Workload("BT4096_V32000_fp32_none", BT=4096, V=32000, dtype=torch.float32, reduction="none", log_target=False),
    Workload("BT4096_V32000_bf16_batchmean", BT=4096, V=32000, dtype=torch.bfloat16, reduction="batchmean", log_target=False),
    Workload("BT4096_V32000_fp16_batchmean", BT=4096, V=32000, dtype=torch.float16, reduction="batchmean", log_target=False),
    Workload("BT16441_V1271_fp32_batchmean", BT=16441, V=1271, dtype=torch.float32, reduction="batchmean", log_target=False),
]

QUICK_WORKLOADS = [
    Workload("BT4096_V16384_fp32_batchmean", BT=4096, V=16384, dtype=torch.float32, reduction="batchmean", log_target=False),
    Workload("BT4096_V32000_fp32_none", BT=4096, V=32000, dtype=torch.float32, reduction="none", log_target=False),
    Workload("BT16441_V1271_fp32_batchmean", BT=16441, V=1271, dtype=torch.float32, reduction="batchmean", log_target=False),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # The test and benchmark build the target as a probability distribution
    # (`torch.randn(B * T, V).softmax(dim=-1)`); with log_target=True the kernel
    # expects that distribution in log space instead.
    target = torch.randn(workload.BT, workload.V, device=device).softmax(dim=-1)
    if workload.log_target:
        target = target.log()
    target = target.to(workload.dtype).contiguous()

    if workload.reduction == "none":
        # An unreduced loss gets a grad_output with the same shape as the output.
        grad_output = torch.randn(workload.BT, workload.V, device=device, dtype=workload.dtype).contiguous()
    else:
        # A reduced loss gets a scalar grad_output: 1.0 when the loss is the last
        # layer, otherwise the upstream scale (the test uses `output * 2.0`).
        grad_output = torch.full((), 2.0, device=device, dtype=workload.dtype)

    return {
        "target": target,
        "grad_output": grad_output,
        "log_target": workload.log_target,
        "reduction": workload.reduction,
    }
