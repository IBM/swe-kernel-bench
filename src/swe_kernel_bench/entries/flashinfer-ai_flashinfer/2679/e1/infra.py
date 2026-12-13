# Upstream legal notices.
# Copyright (c) 2024 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# End upstream legal notices.

"""Workloads for GDN gated-delta-rule T=1 decode with BF16 hidden state.

Shapes follow the Qwen3-Next configuration used by the PR's benchmark
(``benchmarks/bench_gdn_decode.py --preset qwen3-next``): q/k heads = 16,
v heads = 32, head_size = 128, dtype bfloat16.  Batch sizes are the ones the
benchmark and the T=1 test sweep over (1 4 8 16 32 64 128 256 512), restricted
to the range where the T=1 decode path under test is dispatched (B >= 16).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    B: int  # batch size
    H: int  # number of query/key heads
    HV: int  # number of value heads (== gate heads)
    K: int  # head size (key dim)
    V: int  # head size (value dim)


_QWEN3_NEXT = dict(H=16, HV=32, K=128, V=128)

FULL_WORKLOADS = [
    Workload("qwen3next_B16", B=16, **_QWEN3_NEXT),
    Workload("qwen3next_B32", B=32, **_QWEN3_NEXT),
    Workload("qwen3next_B64", B=64, **_QWEN3_NEXT),
    Workload("qwen3next_B128", B=128, **_QWEN3_NEXT),
    Workload("qwen3next_B256", B=256, **_QWEN3_NEXT),
    Workload("qwen3next_B512", B=512, **_QWEN3_NEXT),
]

QUICK_WORKLOADS = [
    Workload("qwen3next_B16", B=16, **_QWEN3_NEXT),
    Workload("qwen3next_B128", B=128, **_QWEN3_NEXT),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    """Build inputs exactly the way the PR's T=1 BF16-state test constructs them.

    tests/gdn/test_decode_delta_rule.py::_test_gdn_decode_bf16_state_t1_kernel:
      q/k/v ~ randn (bfloat16), state ~ randn (bfloat16) in [B, HV, V, K] layout,
      A_log ~ 0.1 * randn (float32), dt_bias ~ 0.1 * randn (float32),
      a ~ 0.1 * randn (bfloat16), b ~ randn (bfloat16).
    """
    B, H, HV = workload.B, workload.H, workload.HV
    K, V = workload.K, workload.V

    q = torch.randn(B, 1, H, K, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, 1, H, K, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, 1, HV, V, device=device, dtype=torch.bfloat16)
    a = 0.1 * torch.randn(B, 1, HV, device=device, dtype=torch.bfloat16)
    b = torch.randn(B, 1, HV, device=device, dtype=torch.bfloat16)
    A_log = 0.1 * torch.randn(HV, device=device, dtype=torch.float32)
    dt_bias = 0.1 * torch.randn(HV, device=device, dtype=torch.float32)
    # H state, [B, HV, V, K] with K fastest (the "pretranspose" layout both
    # kernels consume); updated in place by the kernel.
    initial_state_source = torch.randn(
        B, HV, V, K, device=device, dtype=torch.bfloat16
    )

    return {
        "A_log": A_log,
        "a": a,
        "dt_bias": dt_bias,
        "q": q,
        "k": k,
        "v": v,
        "b": b,
        "initial_state_source": initial_state_source,
        "softplus_beta": 1.0,
        "softplus_threshold": 20.0,
        "scale": 1.0 / (workload.K ** 0.5),
    }
