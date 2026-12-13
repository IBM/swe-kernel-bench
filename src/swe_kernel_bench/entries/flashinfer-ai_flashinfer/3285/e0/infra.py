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

"""Workloads for the mHC post mapping op (HC=4, bf16)."""

from dataclasses import dataclass

import torch

HC = 4


@dataclass
class Workload:
    name: str
    tokens: int
    hidden_size: int
    post_ndim: int = 2


# Shapes from the PR's own benchmark (benchmarks/bench_mhc_post.py:
# DEFAULT_SEQUENCE_LENGTHS x DEFAULT_HIDDEN_SIZES, hc=4) and from the
# correctness test's parametrization (tests/mhc/test_mhc_post.py).
FULL_WORKLOADS = [
    # H=4096 (DeepSeek V4 Flash shape / persistent split path)
    Workload("N1_H4096", tokens=1, hidden_size=4096),
    Workload("N32_H4096", tokens=32, hidden_size=4096),
    Workload("N64_H4096", tokens=64, hidden_size=4096),
    Workload("N128_H4096", tokens=128, hidden_size=4096),
    Workload("N256_H4096", tokens=256, hidden_size=4096),
    Workload("N512_H4096", tokens=512, hidden_size=4096),
    Workload("N1024_H4096", tokens=1024, hidden_size=4096),
    Workload("N2048_H4096", tokens=2048, hidden_size=4096),
    Workload("N4096_H4096", tokens=4096, hidden_size=4096),
    Workload("N8192_H4096", tokens=8192, hidden_size=4096),
    # H=7168 (DeepSeek V4 Pro shape)
    Workload("N1_H7168", tokens=1, hidden_size=7168),
    Workload("N32_H7168", tokens=32, hidden_size=7168),
    Workload("N64_H7168", tokens=64, hidden_size=7168),
    Workload("N128_H7168", tokens=128, hidden_size=7168),
    Workload("N256_H7168", tokens=256, hidden_size=7168),
    Workload("N512_H7168", tokens=512, hidden_size=7168),
    Workload("N1024_H7168", tokens=1024, hidden_size=7168),
    Workload("N2048_H7168", tokens=2048, hidden_size=7168),
    Workload("N4096_H7168", tokens=4096, hidden_size=7168),
    Workload("N8192_H7168", tokens=8192, hidden_size=7168),
    # Hidden sizes from the test parametrization, exercising the other plans.
    Workload("N1_H64", tokens=1, hidden_size=64, post_ndim=1),
    Workload("N6_H127_scalar", tokens=6, hidden_size=127, post_ndim=2),
    Workload("N1_H1536", tokens=1, hidden_size=1536, post_ndim=1),
    Workload("N1_H2048", tokens=1, hidden_size=2048),
    Workload("N1_H8192", tokens=1, hidden_size=8192),
    Workload("N1_H16392_split", tokens=1, hidden_size=16392, post_ndim=1),
]

QUICK_WORKLOADS = [
    Workload("N128_H4096", tokens=128, hidden_size=4096),
    Workload("N1024_H7168", tokens=1024, hidden_size=7168),
    Workload("N6_H127_scalar", tokens=6, hidden_size=127, post_ndim=2),
    Workload("N1_H16392_split", tokens=1, hidden_size=16392, post_ndim=1),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Construction copied from benchmarks/bench_mhc_post.py::_make_inputs and
    # tests/mhc/test_mhc_post.py::_make_inputs: standard normal bf16 activations
    # and fp32 mixing coefficients, all contiguous.
    tokens = workload.tokens
    hidden_size = workload.hidden_size

    x = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device)
    residual = torch.randn(
        (tokens, HC, hidden_size), dtype=torch.bfloat16, device=device
    )
    if workload.post_ndim == 1:
        post_layer_mix = torch.randn(
            (tokens, HC), dtype=torch.float32, device=device
        )
    else:
        post_layer_mix = torch.randn(
            (tokens, HC, 1), dtype=torch.float32, device=device
        )
    comb_res_mix = torch.randn((tokens, HC, HC), dtype=torch.float32, device=device)

    return {
        "x": x.contiguous(),
        "residual": residual.contiguous(),
        "post_layer_mix": post_layer_mix.contiguous(),
        "comb_res_mix": comb_res_mix.contiguous(),
    }
