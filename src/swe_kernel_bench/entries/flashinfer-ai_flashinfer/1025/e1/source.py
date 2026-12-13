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


def source_impl(
    *,
    padded_tensor: torch.Tensor,
    padded_indptr: torch.Tensor,
    original_indptr: torch.Tensor,
) -> torch.Tensor:
    n_rows = padded_indptr.shape[0] - 1
    dim = padded_tensor.shape[1]
    original_nnz = original_indptr[-1].item()

    packed_tensor = torch.empty(
        (original_nnz, dim),
        dtype=padded_tensor.dtype,
        device=padded_tensor.device,
    )

    for i in range(n_rows):
        padded_row_start = padded_indptr[i].item()
        original_row_start = original_indptr[i].item()
        original_row_length = original_indptr[i + 1].item() - original_row_start

        packed_tensor[original_row_start : original_row_start + original_row_length] = (
            padded_tensor[padded_row_start : padded_row_start + original_row_length]
        )

    return packed_tensor
