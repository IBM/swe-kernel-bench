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

"""Workloads for the ngram embedding token-table decode update.

Shapes and tensor construction follow the PR's own benchmark harness
(python/sglang/jit_kernel/benchmark/bench_ngram_update_token_table.py): MAX_CONTEXT_LEN = 4096,
batch sizes [1, 2, 8, 32, 128, 512, 1024, 2048, 4096], max_running_reqs = batch_size + 8,
int32 tokens, int64 row_indices, int32 column_starts drawn uniformly from [0, MAX_CONTEXT_LEN).

Two details are taken from the PR's equivalence test
(python/sglang/jit_kernel/tests/test_ngram_embedding.py::test_update_token_table_decode_matches_general)
instead of the benchmark, because the benchmark leaves them in a state that cannot be compared:
  * row_indices is a random permutation of distinct rows (torch.randperm(max_running_reqs)[:bs]),
    which the benchmark approximates with arange; distinctness is what makes the write set
    conflict-free and the result well defined.
  * the token table starts filled with -1 rather than torch.empty, so untouched entries are
    deterministic.
"""

from dataclasses import dataclass

import torch

MAX_CONTEXT_LEN = 4096


@dataclass
class Workload:
    name: str
    batch_size: int
    max_context_len: int = MAX_CONTEXT_LEN


# Full batch-size sweep from the PR benchmark's `full_range`.
FULL_WORKLOADS = [
    Workload(f"bs{bs}", batch_size=bs) for bs in [1, 2, 8, 32, 128, 512, 1024, 2048, 4096]
]

# The PR benchmark's own `ci_range` = [32, 1024].
QUICK_WORKLOADS = [Workload(f"bs{bs}", batch_size=bs) for bs in [32, 1024]]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    bs = workload.batch_size
    max_context_len = workload.max_context_len
    max_running_reqs = bs + 8

    # One newly decoded token per request.
    tokens = torch.arange(bs, dtype=torch.int32, device=device) + 100
    # Distinct destination rows, so the per-request writes never collide.
    row_indices = torch.randperm(max_running_reqs, device=device)[:bs].to(torch.int64)
    column_starts = torch.randint(
        0, max_context_len, (bs,), dtype=torch.int32, device=device
    )
    # req_lens == 1: the decode condition under which the two paths must agree.
    req_lens = torch.ones(bs, dtype=torch.int32, device=device)
    ne_token_table = torch.full(
        (max_running_reqs, max_context_len), -1, dtype=torch.int32, device=device
    )

    return {
        "tokens": tokens,
        "ne_token_table": ne_token_table,
        "row_indices": row_indices,
        "column_starts": column_starts,
        "req_lens": req_lens,
    }
