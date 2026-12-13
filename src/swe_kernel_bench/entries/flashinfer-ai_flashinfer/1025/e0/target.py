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
import triton
import triton.language as tl


@triton.jit
def _compute_padded_indptr(
    indptr_ptr, padded_indptr_ptr, n_rows, multiple_of, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_rows

    # Load row lengths
    row_start = tl.load(indptr_ptr + offsets, mask=mask, other=0)
    row_end = tl.load(indptr_ptr + offsets + 1, mask=mask, other=0)
    row_lengths = row_end - row_start

    # Compute padded lengths (round up to multiple_of)
    padded_lengths = ((row_lengths + multiple_of - 1) // multiple_of) * multiple_of

    # Compute cumulative sum for padded indptr
    if pid == 0:
        # First element is always 0
        tl.store(padded_indptr_ptr + 0, 0)

    # Store the padded lengths at the correct positions
    tl.store(padded_indptr_ptr + offsets + 1, padded_lengths, mask=mask)


@triton.jit
def _pad_ragged_tensor(
    ragged_tensor_ptr,
    padded_tensor_ptr,
    indptr_ptr,
    padded_indptr_ptr,
    n_rows,
    dim,
    BLOCK_SIZE: tl.constexpr,
    fill_zeros: tl.constexpr,
):
    pid = tl.program_id(0)

    # Process one row per program
    if pid >= n_rows:
        return

    # Get original and padded row information
    row_start = tl.load(indptr_ptr + pid)
    row_end = tl.load(indptr_ptr + pid + 1)
    row_length = row_end - row_start

    padded_row_start = tl.load(padded_indptr_ptr + pid)
    padded_row_end = tl.load(padded_indptr_ptr + pid + 1)
    padded_row_length = padded_row_end - padded_row_start

    # Copy the original data
    for i in range(0, row_length):
        src_offset = (row_start + i) * dim
        dst_offset = (padded_row_start + i) * dim

        # Copy the entire feature vector for this position
        for j in range(0, dim, BLOCK_SIZE):
            j_offsets = j + tl.arange(0, BLOCK_SIZE)
            j_mask = j_offsets < dim
            values = tl.load(ragged_tensor_ptr + src_offset + j_offsets, mask=j_mask)
            tl.store(padded_tensor_ptr + dst_offset + j_offsets, values, mask=j_mask)

    # Zero-pad the remaining positions
    if fill_zeros:
        for i in range(row_length, padded_row_length):
            dst_offset = (padded_row_start + i) * dim

            # Zero out the entire feature vector for this position
            for j in range(0, dim, BLOCK_SIZE):
                j_offsets = j + tl.arange(0, BLOCK_SIZE)
                j_mask = j_offsets < dim
                tl.store(padded_tensor_ptr + dst_offset + j_offsets, 0.0, mask=j_mask)


def max_power_of_2_leq(x: int) -> int:
    r"""Return the maximum power of 2 less than or equal to x."""
    return 1 << (x - 1).bit_length()


def optimized_impl(*, ragged_tensor, indptr, multiple_of):
    # Get dimensions
    n_rows = indptr.shape[0] - 1
    dim = ragged_tensor.shape[1]

    # First compute padded indptr
    padded_indptr = torch.zeros_like(indptr)

    grid_size = triton.cdiv(n_rows, 128)
    _compute_padded_indptr[(grid_size,)](
        indptr, padded_indptr, n_rows, multiple_of, BLOCK_SIZE=128
    )

    # Perform exclusive scan to get final padded_indptr
    padded_indptr[1:] = torch.cumsum(padded_indptr[1:], dim=0)

    # Allocate padded tensor
    total_padded_length = padded_indptr[-1].item()
    padded_ragged_tensor = torch.empty(
        (total_padded_length, dim),
        dtype=ragged_tensor.dtype,
        device=ragged_tensor.device,
    )

    # Pad the tensor
    _pad_ragged_tensor[(n_rows,)](
        ragged_tensor,
        padded_ragged_tensor,
        indptr,
        padded_indptr,
        n_rows,
        dim,
        BLOCK_SIZE=min(max_power_of_2_leq(dim), 16384),
        num_stages=2,
        fill_zeros=True,
    )

    return padded_ragged_tensor, padded_indptr
