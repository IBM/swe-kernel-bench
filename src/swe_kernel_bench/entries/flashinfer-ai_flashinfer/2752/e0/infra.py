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

"""Workloads for top-p probability renormalization."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    vocab_size: int
    top_p: float


# Shapes from the PR's own benchmark (vocab_size=152064, p=0.8,
# batch_size in [1, 2, 4, 8, 16, 32, 64, 128]) and from
# tests/utils/test_sampling.py::test_top_p_renorm_probs
# (vocab_size in [32000, 128256], batch_size in [1, 99, 989], p in [0.1, 0.5, 0.9]).
FULL_WORKLOADS = [
    Workload("bs1_vocab152064_p0.8", batch_size=1, vocab_size=152064, top_p=0.8),
    Workload("bs2_vocab152064_p0.8", batch_size=2, vocab_size=152064, top_p=0.8),
    Workload("bs4_vocab152064_p0.8", batch_size=4, vocab_size=152064, top_p=0.8),
    Workload("bs8_vocab152064_p0.8", batch_size=8, vocab_size=152064, top_p=0.8),
    Workload("bs16_vocab152064_p0.8", batch_size=16, vocab_size=152064, top_p=0.8),
    Workload("bs32_vocab152064_p0.8", batch_size=32, vocab_size=152064, top_p=0.8),
    Workload("bs64_vocab152064_p0.8", batch_size=64, vocab_size=152064, top_p=0.8),
    Workload("bs128_vocab152064_p0.8", batch_size=128, vocab_size=152064, top_p=0.8),
    Workload("bs1_vocab32000_p0.1", batch_size=1, vocab_size=32000, top_p=0.1),
    Workload("bs99_vocab32000_p0.5", batch_size=99, vocab_size=32000, top_p=0.5),
    Workload("bs99_vocab128256_p0.9", batch_size=99, vocab_size=128256, top_p=0.9),
    Workload("bs989_vocab128256_p0.5", batch_size=989, vocab_size=128256, top_p=0.5),
]

QUICK_WORKLOADS = [
    Workload("bs1_vocab152064_p0.8", batch_size=1, vocab_size=152064, top_p=0.8),
    Workload("bs99_vocab32000_p0.5", batch_size=99, vocab_size=32000, top_p=0.5),
    Workload("bs128_vocab152064_p0.8", batch_size=128, vocab_size=152064, top_p=0.8),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Matches tests/utils/test_sampling.py::test_top_p_renorm_probs: uniform
    # random values normalized so every row sums to 1 (the kernels' threshold
    # search assumes non-negative rows summing to 1).
    pre_norm_prob = torch.rand(
        workload.batch_size, workload.vocab_size, device=device, dtype=torch.float32
    )
    probs = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    return {"probs": probs, "top_p": float(workload.top_p)}
