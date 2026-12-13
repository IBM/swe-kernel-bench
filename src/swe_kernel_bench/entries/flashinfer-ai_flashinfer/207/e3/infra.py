# Upstream legal notices.
# Copyright (c) 2023 by FlashInfer team.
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

"""Workloads for fused categorical sampling from a probability matrix."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    d: int


# Shapes from src/test_sampling.cu::TestSamplingFromProb in flashinfer PR #207:
#   for batch_size in {1, 7, 333}: for d in {24, 4096, 32000, 128000}
FULL_WORKLOADS = [
    Workload("bs1_d24", batch_size=1, d=24),
    Workload("bs1_d4096", batch_size=1, d=4096),
    Workload("bs1_d32000", batch_size=1, d=32000),
    Workload("bs1_d128000", batch_size=1, d=128000),
    Workload("bs7_d24", batch_size=7, d=24),
    Workload("bs7_d4096", batch_size=7, d=4096),
    Workload("bs7_d32000", batch_size=7, d=32000),
    Workload("bs7_d128000", batch_size=7, d=128000),
    Workload("bs333_d24", batch_size=333, d=24),
    Workload("bs333_d4096", batch_size=333, d=4096),
    Workload("bs333_d32000", batch_size=333, d=32000),
    Workload("bs333_d128000", batch_size=333, d=128000),
]

QUICK_WORKLOADS = [
    Workload("bs7_d4096", batch_size=7, d=4096),
    Workload("bs333_d32000", batch_size=333, d=32000),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    """Build the probability matrix the way src/test_sampling.cu does.

    `_TestSamplingFromProb` zeroes `probs`, draws one reference token id per row
    uniformly in [0, d - 1] and sets that entry to 1, then draws the uniform
    samples in [0, 1).
    """
    batch_size, d = workload.batch_size, workload.d

    probs = torch.zeros(batch_size, d, dtype=torch.float32, device=device)
    ref_ids = torch.randint(0, d, (batch_size,), device=device)
    probs[torch.arange(batch_size, device=device), ref_ids] = 1.0

    uniform_samples = torch.rand(batch_size, dtype=torch.float32, device=device)

    return {"probs": probs, "uniform_samples": uniform_samples}
