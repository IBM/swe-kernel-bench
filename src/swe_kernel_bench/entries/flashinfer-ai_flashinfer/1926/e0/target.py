# Upstream legal notices.
# Copyright (c) 2019-2023, NVIDIA CORPORATION.  All rights reserved.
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
# Copyright (c) 2020-2023, NVIDIA CORPORATION.  All rights reserved.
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
# Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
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
# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights
# reserved. SPDX-License-Identifier: Apache-2.0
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

"""Fused layernorm CUDA kernel for bfloat16 activations with float32 gamma/beta.

One block per token: block-reduce the mean, block-reduce the variance, then a
normalize + scale + shift pass. The row is cached in dynamic shared memory when
the capacity allows (USE_SHMEM), and both the activation and the affine
parameters are processed two elements at a time (bfloat162 / float2) when the
hidden dimension is even.
"""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <torch/extension.h>

#include <type_traits>

namespace lnorm {

#define FINAL_MASK 0xffffffff

// ---------------------------------------------------------------- type traits
template <typename T>
struct num_elems;
template <>
struct num_elems<float> {
  static constexpr int value = 1;
};
template <>
struct num_elems<float2> {
  static constexpr int value = 2;
};
template <>
struct num_elems<half> {
  static constexpr int value = 1;
};
template <>
struct num_elems<half2> {
  static constexpr int value = 2;
};
template <>
struct num_elems<__nv_bfloat16> {
  static constexpr int value = 1;
};
template <>
struct num_elems<__nv_bfloat162> {
  static constexpr int value = 2;
};

template <typename T, int num>
struct packed_as;
template <typename T>
struct packed_as<T, 1> {
  using type = T;
};
template <>
struct packed_as<half, 2> {
  using type = half2;
};
template <>
struct packed_as<float, 2> {
  using type = float2;
};
template <>
struct packed_as<half2, 1> {
  using type = half;
};
template <>
struct packed_as<float2, 1> {
  using type = float;
};
template <>
struct packed_as<__nv_bfloat16, 2> {
  using type = __nv_bfloat162;
};
template <>
struct packed_as<__nv_bfloat162, 1> {
  using type = __nv_bfloat16;
};

// ------------------------------------------------------------ float2 operators
inline __device__ float2 operator*(float2 a, float2 b) { return make_float2(a.x * b.x, a.y * b.y); }
inline __device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
inline __device__ float2 operator-(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }

inline __device__ float2 operator*(float2 a, float b) { return make_float2(a.x * b, a.y * b); }
inline __device__ float2 operator+(float2 a, float b) { return make_float2(a.x + b, a.y + b); }
inline __device__ float2 operator-(float2 a, float b) { return make_float2(a.x - b, a.y - b); }

// ---------------------------------------------------------------- bf16 helpers
inline __device__ float2 bf1622float2(const __nv_bfloat162 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  float2 f_val;
  f_val.x = __low2float(val);
  f_val.y = __high2float(val);
  return f_val;
#else
  return __bfloat1622float2(val);
#endif
}

inline __device__ __nv_bfloat162 float22bf162(const float2 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  return __floats2bfloat162_rn(val.x, val.y);
#else
  return __float22bfloat162_rn(val);
#endif
}

// -------------------------------------------------------------------- casts
template <typename T_OUT, typename T_IN>
__device__ inline T_OUT cuda_cast(T_IN val) {
  return val;
}

template <>
__device__ inline float2 cuda_cast<float2, float>(float val) {
  return make_float2(val, val);
}

template <>
__device__ inline float2 cuda_cast<float2, half2>(half2 val) {
  return __half22float2(val);
}

template <>
__device__ inline half2 cuda_cast<half2, float2>(float2 val) {
  return __float22half2_rn(val);
}

template <>
__device__ inline float cuda_cast<float, __nv_bfloat16>(__nv_bfloat16 val) {
  return __bfloat162float(val);
}

template <>
__device__ inline float2 cuda_cast<float2, __nv_bfloat162>(__nv_bfloat162 val) {
  return bf1622float2(val);
}

template <>
__device__ inline __nv_bfloat16 cuda_cast<__nv_bfloat16, float>(float val) {
  return __float2bfloat16(val);
}

template <>
__device__ inline __nv_bfloat162 cuda_cast<__nv_bfloat162, float2>(float2 val) {
  return float22bf162(val);
}

template <typename To, typename Ti>
__device__ inline To cuda_sum(Ti val) {
  return cuda_cast<To>(val);
};

template <typename To>
__device__ inline To cuda_sum(float2 val) {
  return cuda_cast<To>(val.x + val.y);
};

// ------------------------------------------------------------------- reduces
template <typename T>
__inline__ __device__ T warpReduceSum(T val) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    val += __shfl_xor_sync(FINAL_MASK, val, mask, 32);
  return val;
}

/* Calculate the sum of all elements in a block */
template <typename T>
__inline__ __device__ T blockReduceSum(T val) {
  static __shared__ T shared[32];
  int lane = threadIdx.x & 0x1f;
  int wid = threadIdx.x >> 5;

  val = warpReduceSum<T>(val);

  if (lane == 0) shared[wid] = val;

  __syncthreads();

  // Modify from blockDim.x << 5 to blockDim.x / 32. to prevent
  // blockDim.x is not divided by 32
  val = (threadIdx.x < (blockDim.x / 32.f)) ? shared[lane] : (T)(0.0f);
  val = warpReduceSum<T>(val);

  return val;
}

// -------------------------------------------------------------------- kernel
template <typename Tf, typename T>
__inline__ __device__ Tf compute_layernorm(Tf val, float s_mean, float s_variance, T const* gemma,
                                           T const* beta, int i) {
  Tf ret = (val - s_mean) * s_variance * cuda_cast<Tf>(gemma[i]);
  if (beta != nullptr) {
    ret = ret + cuda_cast<Tf>(beta[i]);
  }
  return ret;
}

template <typename T, typename Tw, bool USE_SHMEM>
__global__ void generalLayerNorm(T const* input, Tw const* gemma, Tw const* beta, T* normed_output,
                                 float const eps, int tokens, int hidden_dim) {
  constexpr auto num_elems_T = num_elems<T>::value;
  using float_packed_t = typename packed_as<float, num_elems_T>::type;

  extern __shared__ __align__(sizeof(float)) char _shmem[];
  T* shmem = reinterpret_cast<T*>(_shmem);
  __shared__ float s_mean;
  __shared__ float s_variance;

  int const tidx = threadIdx.x;
  int const bidx = blockIdx.x;

  float mean = 0.0f;
  float variance = 0.0f;
  float local_sum = 0.0f;
  float local_var_sum = 0.0f;

  int const n_elems = hidden_dim / num_elems_T;
  for (int i = tidx; i < n_elems; i += blockDim.x) {
    const T val = input[bidx * n_elems + i];
    if constexpr (USE_SHMEM) {
      shmem[i] = val;
    }

    const float_packed_t val_f = cuda_cast<float_packed_t>(val);
    local_sum += cuda_sum<float>(val_f);
  }

  mean = blockReduceSum(local_sum);

  if (threadIdx.x == 0) {
    mean = mean / hidden_dim;
    s_mean = mean;
  }
  __syncthreads();

  for (int i = tidx; i < n_elems; i += blockDim.x) {
    const T val = USE_SHMEM ? shmem[i] : input[bidx * n_elems + i];
    float_packed_t diff = cuda_cast<float_packed_t>(val) - s_mean;
    local_var_sum += cuda_sum<float>(diff * diff);
  }
  variance = blockReduceSum(local_var_sum);

  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_dim + eps);
  }
  __syncthreads();

  for (int i = tidx; i < n_elems; i += blockDim.x) {
    int const index = bidx * n_elems + i;
    const float_packed_t val_f = cuda_cast<float_packed_t>(USE_SHMEM ? shmem[i] : input[index]);
    T val = cuda_cast<T>(compute_layernorm(val_f, s_mean, s_variance, gemma, beta, i));

    normed_output[index] = val;
  }
}

template <typename T, typename Tw>
void dispatch_layernorm_type(T const* input, Tw const* gemma, Tw const* beta, T* normed_output,
                             float const eps, int tokens, int hidden_dim, dim3 const grid,
                             dim3 const block, size_t const shmem_size, cudaStream_t stream) {
  // Do we use shared memory to cache intermediate results
  bool use_shmem = true;
  if (shmem_size >= (48 << 10)) {
    cudaError_t ret = cudaFuncSetAttribute(generalLayerNorm<T, Tw, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_size);
    // Use shared memory when the capacity is enough
    use_shmem = (ret == cudaSuccess);
  }

  if (use_shmem) {
    generalLayerNorm<T, Tw, true><<<grid, block, shmem_size, stream>>>(
        input, gemma, beta, normed_output, eps, tokens, hidden_dim);
  } else {
    generalLayerNorm<T, Tw, false>
        <<<grid, block, 0, stream>>>(input, gemma, beta, normed_output, eps, tokens, hidden_dim);
  }
}

template <typename T, typename Tw>
cudaError_t LayerNorm(T* input, Tw* gemma, Tw* beta, T* out, uint32_t tokens, uint32_t hidden_dim,
                      float eps, cudaStream_t stream) {
  dim3 grid(tokens);
  dim3 block(min(hidden_dim, 1024u));
  // Make sure block.x is multiple of 32 for warp shuffle to work
  block.x = 32 * ((block.x + 31) / 32);

  constexpr size_t vec_size = 2;
  const size_t shmem_size = hidden_dim * sizeof(T);
  bool const use_vec_type = (hidden_dim % vec_size == 0) &&
                            (std::is_same<T, half>::value || std::is_same<T, __nv_bfloat16>::value);

  if (use_vec_type) {
    using Tp = typename packed_as<T, vec_size>::type;
    using Twp = typename packed_as<Tw, vec_size>::type;
    dispatch_layernorm_type(reinterpret_cast<Tp const*>(input), reinterpret_cast<Twp const*>(gemma),
                            reinterpret_cast<Twp const*>(beta), reinterpret_cast<Tp*>(out), eps,
                            tokens, hidden_dim, grid, block, shmem_size, stream);
  } else {
    dispatch_layernorm_type(input, gemma, beta, out, eps, tokens, hidden_dim, grid, block,
                            shmem_size, stream);
  }
  return cudaSuccess;
}

}  // namespace lnorm

void layernorm(at::Tensor output, at::Tensor input, at::Tensor gamma, at::Tensor beta, double eps) {
  TORCH_CHECK(input.dim() == 2, "input must be 2D");
  TORCH_CHECK(gamma.dim() == 1 && beta.dim() == 1, "gamma/beta must be 1D");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16, "input must be bfloat16");
  TORCH_CHECK(gamma.scalar_type() == at::kFloat, "gamma must be float32");
  TORCH_CHECK(beta.scalar_type() == at::kFloat, "beta must be float32");
  TORCH_CHECK(input.size(1) == gamma.size(0) && input.size(1) == beta.size(0));

  unsigned int batch_size = input.size(0);
  unsigned int hidden_size = input.size(1);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  cudaError_t status = lnorm::LayerNorm(
      static_cast<__nv_bfloat16*>(input.data_ptr()), static_cast<float*>(gamma.data_ptr()),
      static_cast<float*>(beta.data_ptr()), static_cast<__nv_bfloat16*>(output.data_ptr()),
      batch_size, hidden_size, static_cast<float>(eps), stream);
  TORCH_CHECK(status == cudaSuccess, "LayerNorm failed: ", cudaGetErrorString(status));
}
"""

_CPP_SRC = r"""
void layernorm(at::Tensor output, at::Tensor input, at::Tensor gamma, at::Tensor beta, double eps);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="flashinfer_mixed_dtype_layernorm",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["layernorm"],
            extra_cuda_cflags=["-O3", "-DENABLE_BF16"],
            verbose=False,
        )
    return _MODULE


def optimized_impl(
    *,
    input: torch.Tensor,
    gemma: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    out = torch.empty_like(input)
    _get_module().layernorm(out, input, gemma, beta, eps)
    return out
