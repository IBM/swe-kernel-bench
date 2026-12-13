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
    n_rows: int
    dim: int
    multiple_of: int
    dtype: torch.dtype = torch.float16


# All workloads come from the parameter grid of
# tests/test_format_conversion.py::test_pack_ragged_tensor:
#   dtype=torch.float16, n_rows in [1, 2, 5, 10], dim in [64, 128, 1024, 4096, 16384],
#   multiple_of in [8, 16, 32, 64, 128], row lengths = randint(1, 100).
FULL_WORKLOADS = [
    Workload("rows1_dim64_mul8", n_rows=1, dim=64, multiple_of=8),
    Workload("rows2_dim128_mul16", n_rows=2, dim=128, multiple_of=16),
    Workload("rows5_dim1024_mul32", n_rows=5, dim=1024, multiple_of=32),
    Workload("rows10_dim64_mul8", n_rows=10, dim=64, multiple_of=8),
    Workload("rows10_dim1024_mul128", n_rows=10, dim=1024, multiple_of=128),
    Workload("rows10_dim4096_mul64", n_rows=10, dim=4096, multiple_of=64),
    Workload("rows10_dim16384_mul128", n_rows=10, dim=16384, multiple_of=128),
]

QUICK_WORKLOADS = [
    Workload("rows2_dim128_mul16", n_rows=2, dim=128, multiple_of=16),
    Workload("rows10_dim1024_mul128", n_rows=10, dim=1024, multiple_of=128),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    n_rows = workload.n_rows
    dim = workload.dim
    multiple_of = workload.multiple_of

    # Random row lengths -> original (packed) indptr, as in the PR's test.
    row_lengths = torch.randint(1, 100, (n_rows,), device=device, dtype=torch.int32)
    original_indptr = torch.zeros(n_rows + 1, dtype=torch.int32, device=device)
    original_indptr[1:] = torch.cumsum(row_lengths, dim=0)

    # Padded indptr: each row length rounded up to a multiple of multiple_of.
    padded_lengths = ((row_lengths + multiple_of - 1) // multiple_of) * multiple_of
    padded_indptr = torch.zeros(n_rows + 1, dtype=torch.int32, device=device)
    padded_indptr[1:] = torch.cumsum(padded_lengths, dim=0)

    # The padded tensor whose rows are to be packed back: zero-filled padding with
    # random data in the valid region (equivalent to the fill_zeros=True padded
    # tensor the test feeds into pack_ragged_tensor).
    padded_nnz = int(padded_indptr[-1].item())
    padded_tensor = torch.zeros(padded_nnz, dim, dtype=workload.dtype, device=device)
    for i in range(n_rows):
        start = int(padded_indptr[i].item())
        length = int(row_lengths[i].item())
        padded_tensor[start : start + length] = torch.randn(
            length, dim, dtype=workload.dtype, device=device
        )

    return {
        "padded_tensor": padded_tensor,
        "padded_indptr": padded_indptr,
        "original_indptr": original_indptr,
    }
