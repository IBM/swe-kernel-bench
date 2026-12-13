# Upstream legal notices.
# Copyright (c) 2023 by FlashInfer team.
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

"""Fused single-pass categorical sampling from a probability matrix (CUDA)."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <cub/block/block_adjacent_difference.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

namespace flashinfer {

template <typename T1, typename T2>
__forceinline__ __device__ __host__ T1 ceil_div(const T1 x, const T2 y) {
  return (x + y - 1) / y;
}

namespace sampling {

using namespace cub;

struct BoolDiffOp {
  __device__ __forceinline__ bool operator()(const bool& lhs, const bool& rhs) const {
    return lhs != rhs;
  }
};

template <typename T, typename ReduceT, uint32_t BLOCK_THREADS, BlockScanAlgorithm ALGORITHM>
union SamplingTempStorage {
  typename BlockScan<T, BLOCK_THREADS, ALGORITHM>::TempStorage scan;
  typename BlockReduce<ReduceT, BLOCK_THREADS>::TempStorage reduce;
  typename BlockAdjacentDifference<bool, BLOCK_THREADS>::TempStorage adj_diff;
  struct {
    int32_t sampled_id;
    ReduceT block_aggregate;
  } data;
};

template <uint32_t vec_size, uint32_t BLOCK_THREADS, BlockScanAlgorithm ALGORITHM, typename T,
          typename ReduceT>
__device__ void DeviceSamplingFromProb(
    uint32_t i, T threshold, T u, T* prob, T& aggregate,
    SamplingTempStorage<T, ReduceT, BLOCK_THREADS, ALGORITHM>* temp_storage) {
  T inclusive_cdf[vec_size];
  bool greater_than_u[vec_size];
  T aggregate_local = T(0);
  T prob_greater_than_threshold[vec_size];
#pragma unroll
  for (uint32_t j = 0; j < vec_size; ++j) {
    prob_greater_than_threshold[j] = (prob[j] > threshold) ? prob[j] : T(0);
  }
  BlockScan<T, BLOCK_THREADS, ALGORITHM>(temp_storage->scan)
      .InclusiveSum<vec_size>(prob_greater_than_threshold, inclusive_cdf, aggregate_local);
  __syncthreads();

#pragma unroll
  for (uint32_t j = 0; j < vec_size; ++j) {
    inclusive_cdf[j] = inclusive_cdf[j] + aggregate;
    greater_than_u[j] = inclusive_cdf[j] > u;
  }
  aggregate += aggregate_local;

  BlockAdjacentDifference<bool, BLOCK_THREADS>(temp_storage->adj_diff)
      .SubtractLeft<vec_size>(greater_than_u, greater_than_u, BoolDiffOp());
  __syncthreads();

  const uint32_t tx = threadIdx.x;

#pragma unroll
  for (uint32_t j = 0; j < vec_size; ++j) {
    if (greater_than_u[j]) {
      temp_storage->data.sampled_id = (i * BLOCK_THREADS + tx) * vec_size + j;
    }
  }
  __syncthreads();
}

template <uint32_t BLOCK_THREADS, BlockScanAlgorithm ALGORITHM, typename DType, typename IdType>
__global__ void SamplingFromProbKernel(DType* probs, DType* uniform_samples, IdType* output,
                                       uint32_t d) {
  const uint32_t bx = blockIdx.x, tx = threadIdx.x;
  constexpr uint32_t vec_size = 16 / sizeof(DType);

  extern __shared__ __align__(alignof(SamplingTempStorage<DType, DType, BLOCK_THREADS, ALGORITHM>))
      uint8_t smem[];
  auto& temp_storage =
      reinterpret_cast<SamplingTempStorage<DType, DType, BLOCK_THREADS, ALGORITHM>&>(smem);

  DType probs_local[vec_size];
  DType aggregate(0);
  float u = uniform_samples[bx];

  for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * vec_size); ++i) {
    if ((i * BLOCK_THREADS + tx) * vec_size < d) {
      *((int4*)probs_local) = *((int4*)&probs[bx * d + (i * BLOCK_THREADS + tx) * vec_size]);
    } else {
      *((int4*)probs_local) = make_int4(0, 0, 0, 0);
    }

    DeviceSamplingFromProb<vec_size, BLOCK_THREADS, ALGORITHM, DType>(i, DType(0), u, probs_local,
                                                                      aggregate, &temp_storage);
    if (aggregate > u) {
      break;
    }
  }
  output[bx] = (aggregate > u) ? temp_storage.data.sampled_id : d - 1;
}

template <typename T, typename IdType>
cudaError_t SamplingFromProb(T* probs, T* uniform_samples, IdType* output, uint32_t batch_size,
                             uint32_t d, cudaStream_t stream = 0) {
  constexpr uint32_t BLOCK_THREADS = 1024;
  constexpr uint32_t vec_size = 16 / sizeof(T);
  if (d % vec_size != 0) {
    return cudaErrorInvalidValue;
  }
  const uint32_t smem_size =
      sizeof(SamplingTempStorage<T, T, BLOCK_THREADS, BLOCK_SCAN_RAKING_MEMOIZE>);
  dim3 nblks(batch_size);
  dim3 nthrs(BLOCK_THREADS);
  void* args[] = {&probs, &uniform_samples, &output, &d};
  auto kernel = SamplingFromProbKernel<BLOCK_THREADS, BLOCK_SCAN_RAKING_MEMOIZE, T, IdType>;
  cudaError_t err = cudaLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream);
  if (err != cudaSuccess) {
    return err;
  }
  return cudaSuccess;
}

}  // namespace sampling
}  // namespace flashinfer

torch::Tensor sampling_from_prob(torch::Tensor probs, torch::Tensor uniform_samples) {
  TORCH_CHECK(probs.is_cuda() && probs.dim() == 2 && probs.scalar_type() == torch::kFloat32);
  TORCH_CHECK(uniform_samples.is_cuda() && uniform_samples.scalar_type() == torch::kFloat32);
  probs = probs.contiguous();
  uniform_samples = uniform_samples.contiguous();
  const uint32_t batch_size = probs.size(0);
  const uint32_t d = probs.size(1);
  auto output = torch::empty({(int64_t)batch_size},
                             torch::dtype(torch::kInt32).device(probs.device()));
  cudaError_t status = flashinfer::sampling::SamplingFromProb<float, int32_t>(
      probs.data_ptr<float>(), uniform_samples.data_ptr<float>(), output.data_ptr<int32_t>(),
      batch_size, d, c10::cuda::getCurrentCUDAStream());
  TORCH_CHECK(status == cudaSuccess, "SamplingFromProb failed: ", cudaGetErrorString(status));
  return output;
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor sampling_from_prob(torch::Tensor probs, torch::Tensor uniform_samples);
"""

_mod = None


def _get_module():
    global _mod
    if _mod is None:
        _mod = load_inline(
            name="fi_pr207_sampling_from_prob",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["sampling_from_prob"],
            extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
            verbose=False,
        )
    return _mod


def optimized_impl(*, probs, uniform_samples):
    return _get_module().sampling_from_prob(probs, uniform_samples)
