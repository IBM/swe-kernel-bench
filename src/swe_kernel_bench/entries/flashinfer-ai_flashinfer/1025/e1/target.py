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
def _pack_ragged_tensor(
    padded_tensor_ptr,
    packed_tensor_ptr,
    padded_indptr_ptr,
    original_indptr_ptr,
    n_rows,
    dim,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    # Process one row per program
    if pid >= n_rows:
        return

    # Get original and padded row information
    original_row_start = tl.load(original_indptr_ptr + pid)
    original_row_end = tl.load(original_indptr_ptr + pid + 1)
    original_row_length = original_row_end - original_row_start

    padded_row_start = tl.load(padded_indptr_ptr + pid)

    # Copy only the original data (not the padding)
    for i in range(0, original_row_length):
        src_offset = (padded_row_start + i) * dim
        dst_offset = (original_row_start + i) * dim

        # Copy the entire feature vector for this position
        for j in range(0, dim, BLOCK_SIZE):
            j_offsets = j + tl.arange(0, BLOCK_SIZE)
            j_mask = j_offsets < dim
            values = tl.load(padded_tensor_ptr + src_offset + j_offsets, mask=j_mask)
            tl.store(packed_tensor_ptr + dst_offset + j_offsets, values, mask=j_mask)


def max_power_of_2_leq(x: int) -> int:
    r"""Return the maximum power of 2 less than or equal to x."""
    return 1 << (x - 1).bit_length()


def optimized_impl(
    *,
    padded_tensor: torch.Tensor,
    padded_indptr: torch.Tensor,
    original_indptr: torch.Tensor,
) -> torch.Tensor:
    r"""Convert a padded ragged tensor back to packed format."""
    # Get dimensions
    n_rows = padded_indptr.shape[0] - 1
    dim = padded_tensor.shape[1]
    original_nnz = original_indptr[-1].item()

    packed_tensor = torch.empty(
        (original_nnz, dim),
        dtype=padded_tensor.dtype,
        device=padded_tensor.device,
    )

    # Pack the tensor by removing padding
    _pack_ragged_tensor[(n_rows,)](
        padded_tensor,
        packed_tensor,
        padded_indptr,
        original_indptr,
        n_rows,
        dim,
        BLOCK_SIZE=min(max_power_of_2_leq(dim), 16384),
        num_stages=2,
    )

    return packed_tensor
