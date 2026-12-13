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

namespace device::ngram_embedding {

__global__ void UpdateTokenTableKernel(
    int batch_size,
    int* tokens,           // [token_num]
    int* ne_token_table,   // [max_running_reqs, max_context_len]
    int max_context_len,   // max_context_len
    long* row_indices,     // [batch_size]
    int* column_starts,    // [batch_size]
    int* req_lens,         // [batch_size]
    int ignore_token_num,  // number of tokens to ignore
    int* ignore_tokens     // [ignore_token_num]
) {
  // Each block processes one request.
  const int req_id = blockIdx.x % batch_size;
  int start = 0;
  int end = 0;
  for (int i = 0; i < req_id; i++) {
    start += req_lens[i];
  }
  end = start + req_lens[req_id];
  // stride loop
  for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
    // Token offset within the current request
    int current_token_offset = i - start;
    // Start index of this request in the token table
    int req_token_table_index = row_indices[req_id] * max_context_len;
    // Position of the current token in the token table
    int current_token_table_index = req_token_table_index + column_starts[req_id] + current_token_offset;
    ne_token_table[current_token_table_index] = tokens[i];
    for (int j = 0; j < ignore_token_num; j++) {
      if (ignore_tokens[j] == tokens[i]) {
        ne_token_table[current_token_table_index] = -tokens[i];
        break;
      }
    }
  }
}

}  // namespace device::ngram_embedding

void update_token_table(
    at::Tensor tokens,
    at::Tensor ne_token_table,
    at::Tensor row_indices,
    at::Tensor column_starts,
    at::Tensor req_lens,
    c10::optional<at::Tensor> ignore_tokens) {
  const bool has_ignore_tokens = ignore_tokens.has_value() && ignore_tokens->numel() > 0;

  const int batch_size = static_cast<int>(req_lens.size(0));
  if (batch_size <= 0) {
    return;
  }

  const int max_context_len = static_cast<int>(ne_token_table.size(1));
  const auto stream = c10::cuda::getCurrentCUDAStream();

  constexpr int BLOCK_THREADS = 256;
  const int grid_size = batch_size;

  int ignore_token_num = 0;
  int* ignore_tokens_typed_ptr = nullptr;
  if (has_ignore_tokens) {
    ignore_token_num = static_cast<int>(ignore_tokens->numel());
    ignore_tokens_typed_ptr = static_cast<int*>(ignore_tokens->data_ptr());
  }

  device::ngram_embedding::UpdateTokenTableKernel<<<grid_size, BLOCK_THREADS, 0, stream>>>(
      batch_size,
      static_cast<int*>(tokens.data_ptr()),
      static_cast<int*>(ne_token_table.data_ptr()),
      max_context_len,
      static_cast<long*>(row_indices.data_ptr()),
      static_cast<int*>(column_starts.data_ptr()),
      static_cast<int*>(req_lens.data_ptr()),
      ignore_token_num,
      ignore_tokens_typed_ptr);
}
"""

_CPP_SRC = r"""
void update_token_table(
    at::Tensor tokens,
    at::Tensor ne_token_table,
    at::Tensor row_indices,
    at::Tensor column_starts,
    at::Tensor req_lens,
    c10::optional<at::Tensor> ignore_tokens);
"""

_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="ngram_embedding_general_src",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["update_token_table"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _MODULE


def source_impl(*, tokens, ne_token_table, row_indices, column_starts, req_lens):
    _module().update_token_table(
        tokens,
        ne_token_table,
        row_indices,
        column_starts,
        req_lens,
        None,
    )
    return ne_token_table
