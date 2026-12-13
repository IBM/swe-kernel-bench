# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao.
#
# Upstream attribution: state-spaces/mamba.
#
# End upstream legal notices.

"""Workloads for Mamba2 gated RMSNorm (vllm-project/vllm PR #20839).

Shapes come from the PR's own benchmark: benchmark_latency.py on
ibm-ai-platform/Bamba-9B-v2 with --input-len 16384 / 32768, --batch-size 1.
For that model hidden_size=4096 and mamba_expand=2, so the gated norm runs on
intermediate_size = 2 * 4096 = 8192 features with n_groups = 1, over
num_tokens = input_len rows (prefill, batch size 1).

The remaining shapes come from the upstream test of the kernel this PR ports
(state-spaces/mamba tests/ops/triton/test_layernorm_gated.py: batch 16,
seqlen 1024, d in {2048, 4096}, eps 1e-5), i.e. 16384 rows of 2048/4096
features.

dtype/value construction follows those same tests: x and z (the gate) are
standard normal in float16, the norm weight is drawn uniformly, eps = 1e-5.
vLLM's own test of this layer (tests/kernels/mamba/test_mamba_mixer2.py) uses
float16 as well, with weight = torch.rand((hidden_size,)) in the layer dtype.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_size: int
    dtype: torch.dtype = torch.float16
    eps: float = 1e-5


FULL_WORKLOADS = [
    # PR benchmark: Bamba-9B-v2, batch 1, input-len 16384 / 32768
    Workload("bamba9b_tokens16384_h8192", num_tokens=16384, hidden_size=8192),
    Workload("bamba9b_tokens32768_h8192", num_tokens=32768, hidden_size=8192),
    # upstream kernel test: batch 16 x seqlen 1024 rows, d = 2048 / 4096
    Workload("mamba_tokens16384_h2048", num_tokens=16384, hidden_size=2048),
    Workload("mamba_tokens16384_h4096", num_tokens=16384, hidden_size=4096),
]

QUICK_WORKLOADS = [
    Workload("bamba9b_tokens16384_h8192", num_tokens=16384, hidden_size=8192),
    Workload("mamba_tokens16384_h4096", num_tokens=16384, hidden_size=4096),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = workload.dtype
    x = torch.randn(workload.num_tokens,
                    workload.hidden_size,
                    dtype=dtype,
                    device=device)
    gate = torch.randn(workload.num_tokens,
                       workload.hidden_size,
                       dtype=dtype,
                       device=device)
    weight = torch.rand(workload.hidden_size, dtype=dtype, device=device)
    return {"x": x, "gate": gate, "weight": weight, "eps": workload.eps}
