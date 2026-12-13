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

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>

namespace device::ngram_embedding {

constexpr int kDecodeBlockSize = 256;
constexpr int kMaxUpdateTokenTableDecodeBlocks = 1024;

__global__ void UpdateTokenTableDecodeKernel(
    int batch_size,
    const int* __restrict__ tokens,           // [batch_size]
    int* __restrict__ ne_token_table,         // [max_running_reqs, max_context_len]
    int max_context_len,                      // max_context_len
    const int64_t* __restrict__ row_indices,  // [batch_size]
    const int* __restrict__ column_starts     // [batch_size]
) {
  for (int req_id = blockIdx.x * blockDim.x + threadIdx.x; req_id < batch_size; req_id += blockDim.x * gridDim.x) {
    const int64_t token_table_offset =
        row_indices[req_id] * static_cast<int64_t>(max_context_len) + column_starts[req_id];
    ne_token_table[token_table_offset] = tokens[req_id];
  }
}

}  // namespace device::ngram_embedding

static inline int div_ceil(int a, int b) {
  return (a + b - 1) / b;
}

void update_token_table_decode(
    at::Tensor tokens,
    at::Tensor ne_token_table,
    at::Tensor row_indices,
    at::Tensor column_starts) {
  const int bs = static_cast<int>(tokens.size(0));
  if (bs <= 0) {
    return;
  }

  const int max_context_len = static_cast<int>(ne_token_table.size(1));
  const auto stream = c10::cuda::getCurrentCUDAStream();

  constexpr int kBlockSize = device::ngram_embedding::kDecodeBlockSize;
  const int grid_size = std::min(
      device::ngram_embedding::kMaxUpdateTokenTableDecodeBlocks, div_ceil(bs, kBlockSize));

  device::ngram_embedding::UpdateTokenTableDecodeKernel<<<grid_size, kBlockSize, 0, stream>>>(
      bs,
      static_cast<const int*>(tokens.data_ptr()),
      static_cast<int*>(ne_token_table.data_ptr()),
      max_context_len,
      static_cast<const int64_t*>(row_indices.data_ptr()),
      static_cast<const int*>(column_starts.data_ptr()));
}
"""

_CPP_SRC = r"""
void update_token_table_decode(
    at::Tensor tokens,
    at::Tensor ne_token_table,
    at::Tensor row_indices,
    at::Tensor column_starts);
"""

_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="ngram_embedding_decode_tgt",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["update_token_table_decode"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _MODULE


def optimized_impl(*, tokens, ne_token_table, row_indices, column_starts, req_lens):
    _module().update_token_table_decode(
        tokens,
        ne_token_table,
        row_indices,
        column_starts,
    )
    return ne_token_table
