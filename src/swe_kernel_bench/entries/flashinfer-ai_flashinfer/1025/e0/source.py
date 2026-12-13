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

import torch


def source_impl(*, ragged_tensor, indptr, multiple_of):
    n_rows = indptr.shape[0] - 1
    dim = ragged_tensor.shape[1]

    # Compute padded lengths for each row
    row_lengths = indptr[1:] - indptr[:-1]
    padded_lengths = ((row_lengths + multiple_of - 1) // multiple_of) * multiple_of

    # Compute padded indptr
    padded_indptr = torch.zeros_like(indptr)
    padded_indptr[1:] = torch.cumsum(padded_lengths, dim=0)

    # Allocate padded tensor
    total_padded_length = padded_indptr[-1].item()
    padded_ragged_tensor = torch.zeros(
        (total_padded_length, dim),
        dtype=ragged_tensor.dtype,
        device=ragged_tensor.device,
    )

    # Copy data from original tensor to padded tensor
    for i in range(n_rows):
        row_start = indptr[i].item()
        row_end = indptr[i + 1].item()
        row_length = row_end - row_start

        padded_row_start = padded_indptr[i].item()

        # Copy the original data
        padded_ragged_tensor[padded_row_start : padded_row_start + row_length] = (
            ragged_tensor[row_start:row_end]
        )

    return padded_ragged_tensor, padded_indptr
