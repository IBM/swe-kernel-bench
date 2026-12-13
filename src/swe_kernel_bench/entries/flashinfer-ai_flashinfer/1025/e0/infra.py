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

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    # Number of ragged rows (batch_size in the PR benchmark, n_rows in the tests).
    n_rows: int
    # Feature dimension D.
    dim: int
    # Alignment target, e.g. 128 for the Blackwell attention kernels.
    multiple_of: int
    # "uniform": rows all have qkv_len entries (PR benchmark construction).
    # "random": row lengths drawn from randint(1, 100) (PR test construction).
    row_lengths: str = "uniform"
    # Row length used by the "uniform" construction.
    qkv_len: int = 0
    dtype: torch.dtype = torch.float16


# Shapes from benchmarks/bench_pad_ragged_tensor.py (batch_size x qkv_len x d,
# multiple_of=128) plus the ragged/random-row-length configs from
# tests/test_format_conversion.py (n_rows, dim, multiple_of, float16).
FULL_WORKLOADS = [
    # PR benchmark grid (uniform row lengths, multiple_of=128).
    Workload("bs11_len500_d2048", n_rows=11, dim=2048, multiple_of=128,
             row_lengths="uniform", qkv_len=500),
    Workload("bs11_len1017_d4096", n_rows=11, dim=4096, multiple_of=128,
             row_lengths="uniform", qkv_len=1017),
    Workload("bs47_len1017_d2048", n_rows=47, dim=2048, multiple_of=128,
             row_lengths="uniform", qkv_len=1017),
    Workload("bs47_len8011_d4096", n_rows=47, dim=4096, multiple_of=128,
             row_lengths="uniform", qkv_len=8011),
    Workload("bs101_len500_d16384", n_rows=101, dim=16384, multiple_of=128,
             row_lengths="uniform", qkv_len=500),
    Workload("bs101_len1017_d4096", n_rows=101, dim=4096, multiple_of=128,
             row_lengths="uniform", qkv_len=1017),
    # PR test configs (random row lengths in [1, 100)).
    Workload("rand_rows10_d1024_m128", n_rows=10, dim=1024, multiple_of=128,
             row_lengths="random"),
    Workload("rand_rows10_d16384_m64", n_rows=10, dim=16384, multiple_of=64,
             row_lengths="random"),
    Workload("rand_rows5_d4096_m32", n_rows=5, dim=4096, multiple_of=32,
             row_lengths="random"),
    # tests/test_format_conversion.py __main__ config: n_rows=100, dim=1024, multiple_of=128.
    Workload("rand_rows100_d1024_m128", n_rows=100, dim=1024, multiple_of=128,
             row_lengths="random"),
]

QUICK_WORKLOADS = [
    Workload("bs11_len500_d2048", n_rows=11, dim=2048, multiple_of=128,
             row_lengths="uniform", qkv_len=500),
    Workload("rand_rows10_d1024_m128", n_rows=10, dim=1024, multiple_of=128,
             row_lengths="random"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    if workload.row_lengths == "uniform":
        # benchmarks/bench_pad_ragged_tensor.py:14
        #   indptr = torch.arange(0, (batch_size + 1) * qkv_len, qkv_len)
        indptr = torch.arange(
            0,
            (workload.n_rows + 1) * workload.qkv_len,
            workload.qkv_len,
            dtype=torch.int32,
            device=device,
        )
    else:
        # tests/test_format_conversion.py:59-64
        #   row_lengths = torch.randint(1, 100, (n_rows,)); indptr = cumsum
        row_lengths = torch.randint(1, 100, (workload.n_rows,), device=device)
        indptr = torch.zeros(workload.n_rows + 1, dtype=torch.int32, device=device)
        indptr[1:] = torch.cumsum(row_lengths, dim=0)

    nnz = int(indptr[-1].item())
    ragged_tensor = torch.randn(
        nnz, workload.dim, dtype=workload.dtype, device=device
    )

    return {
        "ragged_tensor": ragged_tensor,
        "indptr": indptr,
        "multiple_of": workload.multiple_of,
    }
