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

"""Workloads for the mHC pre-map big-fuse finalize op (HC=4, bf16 residual)."""

from dataclasses import dataclass

import torch

HC = 4
MIX = HC * (2 + HC)  # 24: [pre(4), post(4), comb(16)]

RMS_EPS = 1e-6
MHC_PRE_EPS = 1e-6
MHC_SINKHORN_EPS = 1e-6
MHC_POST_MULT_VALUE = 1.0
SINKHORN_REPEAT = 20


@dataclass
class Workload:
    name: str
    tokens: int
    hidden_size: int
    num_splits: int = 1


FULL_WORKLOADS = [
    # Token counts / hidden sizes / split counts from benchmarks/bench_mhc_pre_big_fuse.py
    # (DEFAULT_SEQUENCE_LENGTHS x DEFAULT_HIDDEN_SIZES x DEFAULT_NUM_SPLITS).
    Workload("N1_H4096_S1", tokens=1, hidden_size=4096, num_splits=1),
    Workload("N32_H4096_S1", tokens=32, hidden_size=4096, num_splits=1),
    Workload("N128_H4096_S1", tokens=128, hidden_size=4096, num_splits=1),
    Workload("N512_H4096_S1", tokens=512, hidden_size=4096, num_splits=1),
    Workload("N2048_H4096_S1", tokens=2048, hidden_size=4096, num_splits=1),
    Workload("N8192_H4096_S1", tokens=8192, hidden_size=4096, num_splits=1),
    Workload("N128_H4096_S16", tokens=128, hidden_size=4096, num_splits=16),
    Workload("N2048_H4096_S16", tokens=2048, hidden_size=4096, num_splits=16),
    Workload("N8192_H4096_S16", tokens=8192, hidden_size=4096, num_splits=16),
    Workload("N1_H7168_S1", tokens=1, hidden_size=7168, num_splits=1),
    Workload("N512_H7168_S1", tokens=512, hidden_size=7168, num_splits=1),
    Workload("N2048_H7168_S1", tokens=2048, hidden_size=7168, num_splits=1),
    Workload("N8192_H7168_S1", tokens=8192, hidden_size=7168, num_splits=1),
    Workload("N2048_H7168_S16", tokens=2048, hidden_size=7168, num_splits=16),
    Workload("N8192_H7168_S16", tokens=8192, hidden_size=7168, num_splits=16),
    # tests/mhc/test_mhc_pre_big_fuse.py parametrization: outer_shape/hidden_size in
    # {((2,), 64), ((1,), 4096), ((2, 3), 128)} crossed with num_splits {1, 2, 4, 8, 16}.
    # num_splits 2 / 4 / 8 are separate kernel instantiations (dispatch_pre_big_fuse<NS>)
    # and appear nowhere else in the PR, so they are carried only at these exact shapes.
    Workload("N2_H64_S1", tokens=2, hidden_size=64, num_splits=1),
    Workload("N2_H64_S2", tokens=2, hidden_size=64, num_splits=2),
    Workload("N2_H64_S4", tokens=2, hidden_size=64, num_splits=4),
    Workload("N2_H64_S8", tokens=2, hidden_size=64, num_splits=8),
    Workload("N2_H64_S16", tokens=2, hidden_size=64, num_splits=16),
    Workload("N1_H4096_S2", tokens=1, hidden_size=4096, num_splits=2),
    Workload("N1_H4096_S4", tokens=1, hidden_size=4096, num_splits=4),
    Workload("N1_H4096_S8", tokens=1, hidden_size=4096, num_splits=8),
    Workload("N1_H4096_S16", tokens=1, hidden_size=4096, num_splits=16),
    Workload("N6_H128_S1", tokens=6, hidden_size=128, num_splits=1),
    Workload("N6_H128_S2", tokens=6, hidden_size=128, num_splits=2),
    Workload("N6_H128_S4", tokens=6, hidden_size=128, num_splits=4),
    Workload("N6_H128_S8", tokens=6, hidden_size=128, num_splits=8),
    Workload("N6_H128_S16", tokens=6, hidden_size=128, num_splits=16),
]

QUICK_WORKLOADS = [
    Workload("N2_H64_S1", tokens=2, hidden_size=64, num_splits=1),
    Workload("N6_H128_S2", tokens=6, hidden_size=128, num_splits=2),
    Workload("N6_H128_S4", tokens=6, hidden_size=128, num_splits=4),
    Workload("N1_H4096_S8", tokens=1, hidden_size=4096, num_splits=8),
    Workload("N512_H4096_S1", tokens=512, hidden_size=4096, num_splits=1),
    Workload("N2048_H7168_S16", tokens=2048, hidden_size=7168, num_splits=16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    tokens = workload.tokens
    hidden_size = workload.hidden_size
    num_splits = workload.num_splits
    k = HC * hidden_size

    residual = (
        torch.randn(
            (tokens, HC, hidden_size), dtype=torch.float32, device=device
        )
        * 0.01
    ).bfloat16()
    mhc_scale = torch.randn((3,), dtype=torch.float32, device=device) * 0.1
    mhc_base = torch.randn((MIX,), dtype=torch.float32, device=device) * 0.1

    if num_splits == 1:
        dot_mix = (
            torch.randn((tokens, MIX), dtype=torch.float32, device=device) * 0.01
        )
        sqrsum = torch.rand((tokens,), dtype=torch.float32, device=device) * float(k)
    else:
        dot_mix = (
            torch.randn(
                (num_splits, tokens, MIX), dtype=torch.float32, device=device
            )
            * 0.01
        )
        sqrsum = torch.rand(
            (num_splits, tokens), dtype=torch.float32, device=device
        ) * (float(k) / num_splits)

    return {
        "dot_mix": dot_mix.contiguous(),
        "sqrsum": sqrsum.contiguous(),
        "residual": residual.contiguous(),
        "mhc_scale": mhc_scale.contiguous(),
        "mhc_base": mhc_base.contiguous(),
        "k": k,
        "num_splits": num_splits,
        "rms_eps": RMS_EPS,
        "mhc_pre_eps": MHC_PRE_EPS,
        "mhc_sinkhorn_eps": MHC_SINKHORN_EPS,
        "mhc_post_mult_value": MHC_POST_MULT_VALUE,
        "sinkhorn_repeat": SINKHORN_REPEAT,
    }
