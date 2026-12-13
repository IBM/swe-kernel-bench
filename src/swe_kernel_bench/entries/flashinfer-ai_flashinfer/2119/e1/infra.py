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

"""Workloads for top-k probability renormalization."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    vocab_size: int
    k: int
    distribution: str = "normal1"


# vocab_size / batch_size / k grids come from benchmarks/bench_renorm.py ("top-k
# renorm" loop: vocab_size 128512, batch_size 1..512, k in {10, 100, 1000, 5000},
# normal_distribution(1)/normal_distribution(5)/gumbel_distribution(0.1)).
# The vocab_size=256000, batch_size=4 rows come from the PR description's Ada6000
# numbers, and vocab_size=32000 from tests/utils/test_sampling.py.
FULL_WORKLOADS = [
    Workload("b1_v128512_k10_normal1", batch_size=1, vocab_size=128512, k=10),
    Workload("b1_v128512_k1000_normal1", batch_size=1, vocab_size=128512, k=1000),
    Workload("b16_v128512_k100_normal1", batch_size=16, vocab_size=128512, k=100),
    Workload(
        "b16_v128512_k100_normal5",
        batch_size=16,
        vocab_size=128512,
        k=100,
        distribution="normal5",
    ),
    Workload(
        "b16_v128512_k100_gumbel0.1",
        batch_size=16,
        vocab_size=128512,
        k=100,
        distribution="gumbel0.1",
    ),
    Workload("b64_v128512_k1000_normal1", batch_size=64, vocab_size=128512, k=1000),
    Workload("b128_v128512_k5000_normal1", batch_size=128, vocab_size=128512, k=5000),
    Workload("b256_v128512_k100_normal1", batch_size=256, vocab_size=128512, k=100),
    Workload("b512_v128512_k10_normal1", batch_size=512, vocab_size=128512, k=10),
    Workload("b4_v256000_k10_normal1", batch_size=4, vocab_size=256000, k=10),
    Workload("b4_v256000_k5000_normal1", batch_size=4, vocab_size=256000, k=5000),
    Workload("b99_v32000_k100_normal1", batch_size=99, vocab_size=32000, k=100),
]

QUICK_WORKLOADS = [
    Workload("b1_v128512_k10_normal1", batch_size=1, vocab_size=128512, k=10),
    Workload("b16_v128512_k100_normal1", batch_size=16, vocab_size=128512, k=100),
    Workload("b99_v32000_k100_normal1", batch_size=99, vocab_size=32000, k=100),
]


def _draw_logits(distribution: str, shape, device: str) -> torch.Tensor:
    if distribution == "normal1":
        return torch.randn(shape, device=device) * 1
    if distribution == "normal5":
        return torch.randn(shape, device=device) * 5
    if distribution == "gumbel0.1":
        beta = 0.1
        U = torch.rand(shape, device=device)
        eps = 1e-20
        return torch.log(-torch.log(U + eps) + eps) / beta
    raise ValueError(f"unknown distribution {distribution}")


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    logits = _draw_logits(
        workload.distribution, (workload.batch_size, workload.vocab_size), device
    )
    probs = torch.softmax(logits, dim=-1)
    return {"probs": probs, "top_k": workload.k}
