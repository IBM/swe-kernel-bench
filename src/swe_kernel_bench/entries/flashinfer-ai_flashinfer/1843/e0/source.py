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

"""RMSNorm over the last dimension of a [batch_size, num_heads, head_dim] tensor."""

import functools

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <numeric>

#define FLASHINFER_INLINE inline __attribute__((always_inline)) __device__

#define FLASHINFER_CUDA_CALL(func)  \
  {                                 \
    cudaError_t e = (func);         \
    if (e != cudaSuccess) return e; \
  }

template <typename T1, typename T2>
__forceinline__ __device__ __host__ constexpr T1 ceil_div(const T1 x, const T2 y) noexcept {
  return (x + y - 1) / y;
}

namespace math {

__forceinline__ __device__ float shfl_xor_sync(float x, int lane_mask) {
  float y;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
               : "=f"(y)
               : "f"(x), "r"(lane_mask));
  return y;
}

__forceinline__ __device__ float rsqrt(float x) {
  float y;
  asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

}  // namespace math

// Vector type holding VEC_SIZE elements of T, loaded/stored with a single
// aligned access of sizeof(T) * VEC_SIZE bytes.
template <typename T, size_t VEC_SIZE>
struct alignas(sizeof(T) * VEC_SIZE) vec_t {
  T data[VEC_SIZE];

  FLASHINFER_INLINE T& operator[](size_t i) { return data[i]; }
  FLASHINFER_INLINE const T& operator[](size_t i) const { return data[i]; }
  FLASHINFER_INLINE void fill(float val) {
#pragma unroll
    for (size_t i = 0; i < VEC_SIZE; ++i) data[i] = T(val);
  }
  FLASHINFER_INLINE void load(const T* ptr) {
    *this = *reinterpret_cast<const vec_t<T, VEC_SIZE>*>(ptr);
  }
  FLASHINFER_INLINE void store(T* ptr) const {
    *reinterpret_cast<vec_t<T, VEC_SIZE>*>(ptr) = *this;
  }
};

#define DISPATCH_ALIGNED_VEC_SIZE(aligned_vec_size, ALIGNED_VEC_SIZE, ...) \
  switch (aligned_vec_size) {                                             \
    case 16: {                                                            \
      constexpr size_t ALIGNED_VEC_SIZE = 16;                             \
      __VA_ARGS__                                                         \
      break;                                                              \
    }                                                                     \
    case 8: {                                                             \
      constexpr size_t ALIGNED_VEC_SIZE = 8;                              \
      __VA_ARGS__                                                         \
      break;                                                              \
    }                                                                     \
    case 4: {                                                             \
      constexpr size_t ALIGNED_VEC_SIZE = 4;                              \
      __VA_ARGS__                                                         \
      break;                                                              \
    }                                                                     \
    case 2: {                                                             \
      constexpr size_t ALIGNED_VEC_SIZE = 2;                              \
      __VA_ARGS__                                                         \
      break;                                                              \
    }                                                                     \
    case 1: {                                                             \
      constexpr size_t ALIGNED_VEC_SIZE = 1;                              \
      __VA_ARGS__                                                         \
      break;                                                              \
    }                                                                     \
    default: {                                                            \
      return cudaErrorInvalidValue;                                       \
    }                                                                     \
  }

namespace fi_norm {

template <uint32_t VEC_SIZE, typename T>
__global__ void RMSNormKernel(T* __restrict__ input, T* __restrict__ weight, T* __restrict__ output,
                              const uint32_t d, const uint32_t stride_input,
                              const uint32_t stride_output, float weight_bias, float eps) {
  const uint32_t bx = blockIdx.x;
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  constexpr uint32_t warp_size = 32;
  const uint32_t num_warps = blockDim.y;
  // NOTE(Zihao): it's guaranteed that num_warps should be smaller than 32
  const uint32_t thread_id = tx + ty * warp_size;
  const uint32_t num_threads = num_warps * warp_size;
  const uint32_t rounds = ceil_div(d, VEC_SIZE * num_threads);
  extern __shared__ float smem[];

  float sum_sq = 0.f;

#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;");
#endif

  for (uint32_t i = 0; i < rounds; i++) {
    vec_t<T, VEC_SIZE> input_vec;
    input_vec.fill(0.f);
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      input_vec.load(input + bx * stride_input + i * num_threads * VEC_SIZE + thread_id * VEC_SIZE);
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; j++) {
      sum_sq += float(input_vec[j]) * float(input_vec[j]);
    }
  }

  // first, warp reduce sum
#pragma unroll
  for (uint32_t offset = warp_size / 2; offset > 0; offset /= 2) {
    sum_sq += math::shfl_xor_sync(sum_sq, offset);
  }

  smem[ty] = sum_sq;
  __syncthreads();
  // then, cross warp reduce sum using only the first warp
  if (ty == 0) {
    sum_sq = (tx < num_warps) ? smem[tx] : 0.f;
#pragma unroll
    for (uint32_t offset = warp_size / 2; offset > 0; offset /= 2) {
      sum_sq += math::shfl_xor_sync(sum_sq, offset);
    }
    smem[0] = sum_sq;
  }
  __syncthreads();

  float rms_rcp = math::rsqrt(smem[0] / float(d) + eps);

  for (uint32_t i = 0; i < rounds; i++) {
    vec_t<T, VEC_SIZE> input_vec;
    vec_t<T, VEC_SIZE> weight_vec;
    vec_t<T, VEC_SIZE> output_vec;
    input_vec.fill(0.f);
    weight_vec.fill(0.f);
    if ((i * num_threads + thread_id) * VEC_SIZE < d) {
      input_vec.load(input + bx * stride_input + i * num_threads * VEC_SIZE + thread_id * VEC_SIZE);
      weight_vec.load(weight + i * num_threads * VEC_SIZE + thread_id * VEC_SIZE);
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; j++) {
      output_vec[j] = float(input_vec[j]) * rms_rcp * (weight_bias + float(weight_vec[j]));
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

template <typename T>
cudaError_t RMSNorm(T* input, T* weight, T* output, uint32_t batch_size, uint32_t d,
                    uint32_t stride_input, uint32_t stride_output, float eps = 1e-5,
                    bool enable_pdl = false, cudaStream_t stream = 0) {
  const uint32_t vec_size = std::gcd(16 / sizeof(T), d);

  const uint32_t block_size = std::min<uint32_t>(1024, d / vec_size);
  const uint32_t num_warps = ceil_div(block_size, 32);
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
    FLASHINFER_CUDA_CALL(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    FLASHINFER_CUDA_CALL(cudaLaunchKernelEx(&config, kernel, input, weight, output, d, stride_input,
                                            stride_output, weight_bias, eps));
  });
  return cudaSuccess;
}

}  // namespace fi_norm

void rmsnorm(at::Tensor output, at::Tensor input, at::Tensor weight, double eps) {
  TORCH_CHECK(input.stride(-1) == 1);
  TORCH_CHECK(output.stride(-1) == 1);
  TORCH_CHECK(weight.stride(-1) == 1);
  TORCH_CHECK(input.dim() == 2);   // input: (batch_size, hidden_size)
  TORCH_CHECK(weight.dim() == 1);  // weight: (hidden_size)
  TORCH_CHECK(input.size(1) == weight.size(0));
  unsigned int batch_size = input.size(0);
  unsigned int hidden_size = input.size(1);
  TORCH_CHECK(output.size(0) == batch_size);
  TORCH_CHECK(output.size(1) == hidden_size);
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  cudaError_t status;
  if (input.scalar_type() == at::ScalarType::Half) {
    status = fi_norm::RMSNorm(static_cast<half*>(input.data_ptr()),
                           static_cast<half*>(weight.data_ptr()),
                           static_cast<half*>(output.data_ptr()), batch_size, hidden_size,
                           input.stride(0), output.stride(0), eps, false, stream);
  } else if (input.scalar_type() == at::ScalarType::BFloat16) {
    status = fi_norm::RMSNorm(static_cast<__nv_bfloat16*>(input.data_ptr()),
                           static_cast<__nv_bfloat16*>(weight.data_ptr()),
                           static_cast<__nv_bfloat16*>(output.data_ptr()), batch_size, hidden_size,
                           input.stride(0), output.stride(0), eps, false, stream);
  } else {
    TORCH_CHECK(false, "Unsupported dtype");
  }
  TORCH_CHECK(status == cudaSuccess, "RMSNorm failed with error code ",
              cudaGetErrorString(status));
}
"""

_CPP_SRC = r"""
void rmsnorm(at::Tensor output, at::Tensor input, at::Tensor weight, double eps);
"""


@functools.lru_cache(maxsize=1)
def _module():
    return load_inline(
        name="qknorm_source_rmsnorm",
        cpp_sources=_CPP_SRC,
        cuda_sources=_CUDA_SRC,
        functions=["rmsnorm"],
        extra_cuda_cflags=[
            "-O3",
            # flashinfer compiles this kernel with the implicit
            # half/bfloat16 <-> float conversions enabled.
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
        verbose=False,
    )


def source_impl(*, input, weight, eps):
    mod = _module()
    batch_size, num_heads, head_dim = input.shape
    # the kernel takes a 2D (num_rows, hidden_size) tensor
    input_2d = input.reshape(batch_size * num_heads, head_dim)
    output_2d = torch.empty_like(input_2d)
    mod.rmsnorm(output_2d, input_2d, weight, eps)
    return output_2d.view(batch_size, num_heads, head_dim)
