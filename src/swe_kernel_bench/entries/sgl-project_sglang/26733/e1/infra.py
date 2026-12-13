# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Upstream attribution: vllm-project/vllm.
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 SGLang Team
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
# Upstream attribution: vllm-project/vllm.
#
# End upstream legal notices.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int          # rows (M) seen by the gated norm
    hidden_size: int         # per-rank mamba intermediate size (N)
    group_size: int          # hidden_size // n_groups_per_rank
    dtype: torch.dtype = torch.bfloat16
    eps: float = 1e-5


# Shapes follow NVIDIA-Nemotron-3-Super-120B-A12B-BF16 (the model the PR
# benchmarks) as launched in the PR: --tp 4 --ep 4, BF16.
#   mamba intermediate_size = mamba_num_heads(128) * mamba_head_dim(64) = 8192
#   mamba_n_groups = 8  ->  group_size = 8192 // 8 = 1024
# With --tp 4 each rank holds hidden_size = 2048 with n_groups = 2 (group_size
# stays 1024). Token counts come from the PR's own runs: BS = 1 decode (all the
# reported TPS numbers are "for BS = 1") and --max-running-requests 512.
FULL_WORKLOADS = [
    Workload("tp4_decode_bs1_h2048_g1024", num_tokens=1, hidden_size=2048, group_size=1024),
    Workload("tp4_decode_bs512_h2048_g1024", num_tokens=512, hidden_size=2048, group_size=1024),
    # test/registered/layers/mamba/test_mamba2_mixer.py: batch_size=8, seq_len=128
    # -> 1024 tokens, (hidden_size, n_groups) = (100, 4) sharded over NUM_GPUS = 2
    # -> per-rank hidden 50, group_size 25 (non power-of-two group), dtype float16.
    Workload(
        "mixer_test_t1024_h50_g25",
        num_tokens=1024,
        hidden_size=50,
        group_size=25,
        dtype=torch.float16,
    ),
]

QUICK_WORKLOADS = [
    Workload("tp4_decode_bs1_h2048_g1024", num_tokens=1, hidden_size=2048, group_size=1024),
    Workload("tp4_decode_bs512_h2048_g1024", num_tokens=512, hidden_size=2048, group_size=1024),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # Matches the construction in test_mamba2_mixer.py / test_fla_layernorm_guard.py:
    # standard-normal activations and gate, uniform [0,1) norm weight.
    x = torch.randn(
        workload.num_tokens, workload.hidden_size, dtype=workload.dtype, device=device
    )
    gate = torch.randn(
        workload.num_tokens, workload.hidden_size, dtype=workload.dtype, device=device
    )
    weight = torch.rand(workload.hidden_size, dtype=workload.dtype, device=device)
    return {
        "x": x,
        "gate": gate,
        "weight": weight,
        "group_size": workload.group_size,
        "eps": workload.eps,
    }
