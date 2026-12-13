# Upstream legal notices.
# Copyright (c) 2020-2022, NVIDIA CORPORATION.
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

"""Exact part of the KernelSHAP dataset scatter (CUDA)."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

template <typename DataT, typename IdxT>
__global__ void exact_rows_kernel(float* X,
                                  IdxT nrows_X,
                                  IdxT ncols,
                                  DataT* background,
                                  IdxT nrows_background,
                                  DataT* dataset,
                                  DataT* observation)
{
  // Each block processes one row of X. Columns are iterated over by blockDim.x at a time to ensure
  // data coelescing
  int col = threadIdx.x;
  int row = blockIdx.x * ncols;

  while (col < ncols) {
    // Load the X idx for the current column
    int curr_X = (int)X[row + col];

    // Iterate over nrows_background
    for (int row_idx = blockIdx.x * nrows_background;
         row_idx < blockIdx.x * nrows_background + nrows_background;
         row_idx += 1) {
      if (curr_X == 0) {
        dataset[row_idx * ncols + col] = background[(row_idx % nrows_background) * ncols + col];
      } else {
        dataset[row_idx * ncols + col] = observation[col];
      }
    }
    // Increment the column
    col += blockDim.x;
  }
}

void exact_rows_launch(torch::Tensor X,
                       torch::Tensor background,
                       torch::Tensor observation,
                       torch::Tensor dataset,
                       int64_t nrows_X,
                       int64_t ncols,
                       int64_t nrows_background)
{
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  int nthreads = (int)std::min<int64_t>(512, ncols);
  int nblks    = (int)nrows_X;

  if (nblks > 0) {
    exact_rows_kernel<float, int><<<nblks, nthreads, 0, stream>>>(X.data_ptr<float>(),
                                                                 (int)nrows_X,
                                                                 (int)ncols,
                                                                 background.data_ptr<float>(),
                                                                 (int)nrows_background,
                                                                 dataset.data_ptr<float>(),
                                                                 observation.data_ptr<float>());
  }
}
"""

_CPP_SRC = r"""
void exact_rows_launch(torch::Tensor X,
                       torch::Tensor background,
                       torch::Tensor observation,
                       torch::Tensor dataset,
                       int64_t nrows_X,
                       int64_t ncols,
                       int64_t nrows_background);
"""

_mod = load_inline(
    name="kshap_exact_rows_source",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["exact_rows_launch"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def source_impl(*, X, background, observation, dataset, nrows_exact, ncols, nrows_background):
    _mod.exact_rows_launch(X, background, observation, dataset,
                           nrows_exact, ncols, nrows_background)
    return dataset
