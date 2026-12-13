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
# Copyright 2025 SGLang Team. All Rights Reserved.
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
# SPDX-License-Identifier: Apache-2.0
#
# Upstream attribution: hao-ai-lab/FastVideo, vllm-project/vllm.
#
# End upstream legal notices.

"""RMSNorm via the per-row CUDA kernel."""

import functools

import torch
from torch.utils.cpp_extension import load_inline

_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <numeric>
#include <algorithm>

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

__forceinline__ __device__ float shfl_xor_sync_f32(float x, int lane_mask) {
  float y;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
               : "=f"(y)
               : "f"(x), "r"(lane_mask));
  return y;
}

__forceinline__ __device__ float rsqrt_approx(float x) {
  float y;
  asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// __half / __nv_bfloat16 have no implicit conversion to float in device code.
__forceinline__ __device__ float to_float(__half x) { return __half2float(x); }
__forceinline__ __device__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
__forceinline__ __device__ float to_float(float x) { return x; }

template <typename T>
__forceinline__ __device__ T from_float(float x);
template <>
__forceinline__ __device__ __half from_float<__half>(float x) { return __float2half(x); }
template <>
__forceinline__ __device__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) {
  return __float2bfloat16(x);
}
template <>
__forceinline__ __device__ float from_float<float>(float x) { return x; }

// Vectorized register tile of VEC_SIZE elements of type T, loaded/stored with a
// single aligned access (the access width VEC_SIZE * sizeof(T) is 16B whenever
// the row length permits it).
template <typename T, uint32_t VEC_SIZE>
struct vec_t {
  T data[VEC_SIZE];

  __forceinline__ __device__ void fill(float v) {
#pragma unroll
    for (uint32_t i = 0; i < VEC_SIZE; ++i) data[i] = from_float<T>(v);
  }
  __forceinline__ __device__ void load(const T* ptr) {
    constexpr uint32_t kBytes = VEC_SIZE * sizeof(T);
    if constexpr (kBytes == 16) {
      *reinterpret_cast<uint4*>(data) = *reinterpret_cast<const uint4*>(ptr);
    } else if constexpr (kBytes == 8) {
      *reinterpret_cast<uint2*>(data) = *reinterpret_cast<const uint2*>(ptr);
    } else if constexpr (kBytes == 4) {
      *reinterpret_cast<uint32_t*>(data) = *reinterpret_cast<const uint32_t*>(ptr);
    } else {
#pragma unroll
      for (uint32_t i = 0; i < VEC_SIZE; ++i) data[i] = ptr[i];
    }
  }
  __forceinline__ __device__ void store(T* ptr) const {
    constexpr uint32_t kBytes = VEC_SIZE * sizeof(T);
    if constexpr (kBytes == 16) {
      *reinterpret_cast<uint4*>(ptr) = *reinterpret_cast<const uint4*>(data);
    } else if constexpr (kBytes == 8) {
      *reinterpret_cast<uint2*>(ptr) = *reinterpret_cast<const uint2*>(data);
    } else if constexpr (kBytes == 4) {
      *reinterpret_cast<uint32_t*>(ptr) = *reinterpret_cast<const uint32_t*>(data);
    } else {
#pragma unroll
      for (uint32_t i = 0; i < VEC_SIZE; ++i) ptr[i] = data[i];
    }
  }
  __forceinline__ __device__ T& operator[](uint32_t i) { return data[i]; }
  __forceinline__ __device__ const T& operator[](uint32_t i) const { return data[i]; }
};

// One block per row: the block reduces the row's sum of squares across its
// warps through shared memory, then rescales and writes the row back.
template <uint32_t VEC_SIZE, typename T>
__global__ void RMSNormKernel(T* __restrict__ input, T* __restrict__ weight,
                              T* __restrict__ output, const uint32_t d,
                              const uint32_t stride_input, const uint32_t stride_output,
                              float weight_bias, float eps) {
  const uint32_t bx = blockIdx.x;
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  constexpr uint32_t warp_size = 32;
  const uint32_t num_warps = blockDim.y;
  const uint32_t thread_id = tx + ty * warp_size;
  const uint32_t num_threads = num_warps * warp_size;
  const uint32_t rounds = CEIL_DIV(d, VEC_SIZE * num_threads);
  extern __shared__ float smem[];

  float sum_sq = 0.f;

#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;");
#endif

  for (uint32_t i = 0; i < rounds; i++) {
    vec_t<T, VEC_SIZE> input_vec;
    input_vec.fill(0.f);
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      input_vec.load(input + bx * stride_input + i * num_threads * VEC_SIZE +
                     thread_id * VEC_SIZE);
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; j++) {
      sum_sq += to_float(input_vec[j]) * to_float(input_vec[j]);
    }
  }

  // first, warp reduce sum
#pragma unroll
  for (uint32_t offset = warp_size / 2; offset > 0; offset /= 2) {
    sum_sq += shfl_xor_sync_f32(sum_sq, offset);
  }

  smem[ty] = sum_sq;
  __syncthreads();
  // then, cross warp reduce sum using only the first warp
  if (ty == 0) {
    sum_sq = (tx < num_warps) ? smem[tx] : 0.f;
#pragma unroll
    for (uint32_t offset = warp_size / 2; offset > 0; offset /= 2) {
      sum_sq += shfl_xor_sync_f32(sum_sq, offset);
    }
    smem[0] = sum_sq;
  }
  __syncthreads();

  float rms_rcp = rsqrt_approx(smem[0] / float(d) + eps);

  for (uint32_t i = 0; i < rounds; i++) {
    vec_t<T, VEC_SIZE> input_vec;
    vec_t<T, VEC_SIZE> weight_vec;
    vec_t<T, VEC_SIZE> output_vec;
    input_vec.fill(0.f);
    weight_vec.fill(0.f);
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      input_vec.load(input + bx * stride_input + i * num_threads * VEC_SIZE +
                     thread_id * VEC_SIZE);
      weight_vec.load(weight + i * num_threads * VEC_SIZE + thread_id * VEC_SIZE);
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; j++) {
      output_vec[j] = from_float<T>(to_float(input_vec[j]) * rms_rcp *
                                    (weight_bias + to_float(weight_vec[j])));
    }
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      output_vec.store(output + bx * stride_output + i * num_threads * VEC_SIZE +
                       thread_id * VEC_SIZE);
    }
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

#define DISPATCH_ALIGNED_VEC_SIZE(aligned_vec_size, VEC_SIZE, ...)         \
  switch (aligned_vec_size) {                                              \
    case 16: { constexpr uint32_t VEC_SIZE = 16; __VA_ARGS__ break; }      \
    case 8: { constexpr uint32_t VEC_SIZE = 8; __VA_ARGS__ break; }        \
    case 4: { constexpr uint32_t VEC_SIZE = 4; __VA_ARGS__ break; }        \
    case 2: { constexpr uint32_t VEC_SIZE = 2; __VA_ARGS__ break; }        \
    case 1: { constexpr uint32_t VEC_SIZE = 1; __VA_ARGS__ break; }        \
    default: {                                                            \
      TORCH_CHECK(false, "Unsupported aligned_vec_size: ", aligned_vec_size); \
    }                                                                     \
  }

template <typename T>
void launch_rmsnorm(T* input, T* weight, T* output, uint32_t batch_size, uint32_t d,
                    uint32_t stride_input, uint32_t stride_output, float eps, bool enable_pdl,
                    cudaStream_t stream) {
  const uint32_t vec_size = std::gcd(16 / sizeof(T), (size_t)d);

  const uint32_t block_size = std::min<uint32_t>(1024, d / vec_size);
  const uint32_t num_warps = CEIL_DIV(block_size, 32);
  dim3 nblks(batch_size);
  dim3 nthrs(32, num_warps);
  const uint32_t smem_size = num_warps * sizeof(float);
  float weight_bias = 0.f;

  cudaLaunchConfig_t config;
  config.gridDim = nblks;
  config.blockDim = nthrs;
  config.dynamicSmemBytes = smem_size;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;

  DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {
    auto kernel = RMSNormKernel<VEC_SIZE, T>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    cudaLaunchKernelEx(&config, kernel, input, weight, output, d, stride_input, stride_output,
                       weight_bias, eps);
  });
}

at::Tensor rmsnorm(at::Tensor input, at::Tensor weight, double eps) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(input.dim() == 2, "input must be 2D (num_tokens, hidden_size)");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(), "inputs must be contiguous");

  auto output = at::empty_like(input);
  const uint32_t batch_size = input.size(0);
  const uint32_t d = input.size(1);
  const uint32_t stride_input = input.stride(0);
  const uint32_t stride_output = output.stride(0);
  const c10::cuda::OptionalCUDAGuard device_guard(input.device());
  auto stream = c10::cuda::getCurrentCUDAStream();

  // Programmatic dependent launch is used on Hopper and newer, where the device
  // code also emits the griddepcontrol pair.
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, input.device().index());
  const bool enable_pdl = (major >= 9);

  if (input.scalar_type() == at::kBFloat16) {
    launch_rmsnorm<__nv_bfloat16>(
        reinterpret_cast<__nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(weight.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), batch_size, d, stride_input,
        stride_output, (float)eps, enable_pdl, stream);
  } else if (input.scalar_type() == at::kHalf) {
    launch_rmsnorm<__half>(reinterpret_cast<__half*>(input.data_ptr()),
                           reinterpret_cast<__half*>(weight.data_ptr()),
                           reinterpret_cast<__half*>(output.data_ptr()), batch_size, d,
                           stride_input, stride_output, (float)eps, enable_pdl, stream);
  } else {
    TORCH_CHECK(false, "unsupported dtype for rmsnorm");
  }
  return output;
}
"""

_CPP = "at::Tensor rmsnorm(at::Tensor input, at::Tensor weight, double eps);"


@functools.lru_cache(maxsize=1)
def _mod():
    return load_inline(
        name="rmsnorm_cuda_ext",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["rmsnorm"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


def source_impl(*, x: torch.Tensor, weight: torch.Tensor, eps: float):
    shape = x.shape
    x = x.reshape(-1, shape[-1])
    out = _mod().rmsnorm(x.contiguous(), weight.contiguous(), eps)
    return out.view(shape)
