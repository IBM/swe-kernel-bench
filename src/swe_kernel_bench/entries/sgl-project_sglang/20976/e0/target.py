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

"""Single-pass elementwise CUDA kernel resolving future token IDs in-place."""

from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

template <typename T>
__global__ void resolve_future_token_ids_kernel(T* __restrict__ input_ids, const T* __restrict__ future_map, size_t n) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    T val = input_ids[idx];
    if (val < 0) {
      T key = -val;
      if (key < 0) key = 0;  // clamp for overflow
      input_ids[idx] = future_map[key];
    }
  }
}

constexpr size_t kBlockSize = 256;

inline size_t div_ceil(size_t a, size_t b) {
  return (a + b - 1) / b;
}

}  // namespace

void resolve_future_token_ids(torch::Tensor input_ids, torch::Tensor future_map) {
  TORCH_CHECK(input_ids.is_cuda(), "input_ids must be a CUDA tensor");
  TORCH_CHECK(future_map.is_cuda(), "future_map must be a CUDA tensor");
  TORCH_CHECK(input_ids.dim() == 1, "input_ids must be 1-D");
  TORCH_CHECK(future_map.dim() == 1, "future_map must be 1-D");
  TORCH_CHECK(input_ids.is_contiguous(), "input_ids must be contiguous");
  TORCH_CHECK(future_map.is_contiguous(), "future_map must be contiguous");
  TORCH_CHECK(
      input_ids.scalar_type() == future_map.scalar_type(),
      "input_ids and future_map must share dtype");

  const size_t num_tokens = static_cast<size_t>(input_ids.numel());
  if (num_tokens == 0) return;

  const size_t grid_size = div_ceil(num_tokens, kBlockSize);
  auto stream = c10::cuda::getCurrentCUDAStream();

  if (input_ids.scalar_type() == at::ScalarType::Int) {
    resolve_future_token_ids_kernel<int32_t><<<grid_size, kBlockSize, 0, stream>>>(
        static_cast<int32_t*>(input_ids.data_ptr()),
        static_cast<const int32_t*>(future_map.data_ptr()),
        num_tokens);
  } else if (input_ids.scalar_type() == at::ScalarType::Long) {
    resolve_future_token_ids_kernel<int64_t><<<grid_size, kBlockSize, 0, stream>>>(
        static_cast<int64_t*>(input_ids.data_ptr()),
        static_cast<const int64_t*>(future_map.data_ptr()),
        num_tokens);
  } else {
    TORCH_CHECK(false, "resolve_future_token_ids supports only int32 and int64");
  }
}
"""

_CPP_SOURCE = r"""
void resolve_future_token_ids(torch::Tensor input_ids, torch::Tensor future_map);
"""

_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="resolve_future_token_ids_kernel_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["resolve_future_token_ids"],
            verbose=False,
        )
    return _MODULE


# Build at import time so compilation never lands inside the timed region.
_module()


def optimized_impl(
    *, input_ids: torch.Tensor, future_token_ids_map: torch.Tensor
) -> torch.Tensor:
    _module().resolve_future_token_ids(input_ids, future_token_ids_map)
    return input_ids
