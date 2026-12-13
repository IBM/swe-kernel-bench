# Upstream legal notices.
# Copyright 2023-2024 SGLang Team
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

"""Workloads for the kv-canary scatter_req_token_ids kernel.

Shapes come from the PR's own benchmark grid (bs x seq_len) and the input tensors are
built the way that benchmark builds them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    bs: int
    seq_len: int


# Benchmark grid from bench_scatter_req_token_ids.py:
#   _BS_AXIS_FULL      = [1, 8, 64, 256]
#   _SEQ_LEN_AXIS_FULL = [128, 512, 2048, 8192]
_BS_AXIS = [1, 8, 64, 256]
_SEQ_LEN_AXIS = [128, 512, 2048, 8192]

FULL_WORKLOADS = [
    Workload(name=f"bs{bs}_seq{seq_len}", bs=bs, seq_len=seq_len)
    for bs in _BS_AXIS
    for seq_len in _SEQ_LEN_AXIS
]

# The benchmark's CI subset: _BS_AXIS_CI = [1, 64], _SEQ_LEN_AXIS_CI = [512, 2048].
_QUICK_CASES = [(1, 512), (64, 2048)]
QUICK_WORKLOADS = [
    Workload(name=f"bs{bs}_seq{seq_len}", bs=bs, seq_len=seq_len)
    for bs, seq_len in _QUICK_CASES
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    """Build the scatter inputs exactly as the PR's benchmark does.

    Mirrors ``_build_inputs(bs, seq_len, device)``:
      * ``flat_in``: [bs * seq_len] int64 token ids drawn from [0, 2**30)
      * ``offsets``: [bs + 1] int64 cumsum of per-req lengths (all equal to seq_len)
      * ``req_pool_indices``: [bs] int64, ``arange(1, bs + 1)`` (row 0 left untouched)
      * ``pool_out``: [max(bs + 1, 4), seq_len + 1] int32 zeros, mutated in place
    """
    bs = workload.bs
    seq_len = workload.seq_len

    max_reqs = max(bs + 1, 4)
    max_context_len = max(seq_len + 1, 1)
    total_tokens = bs * seq_len

    flat_in = torch.randint(
        low=0,
        high=1 << 30,
        size=(total_tokens,),
        dtype=torch.int64,
        device=device,
    )
    lens = torch.full((bs,), seq_len, dtype=torch.int64, device=device)
    offsets = torch.zeros(bs + 1, dtype=torch.int64, device=device)
    offsets[1:] = torch.cumsum(lens, dim=0)

    req_pool_indices = torch.arange(1, bs + 1, dtype=torch.int64, device=device)
    pool_out = torch.zeros(
        (max_reqs, max_context_len), dtype=torch.int32, device=device
    )

    return {
        "flat_in": flat_in,
        "offsets": offsets,
        "req_pool_indices": req_pool_indices,
        "pool_out": pool_out,
    }
