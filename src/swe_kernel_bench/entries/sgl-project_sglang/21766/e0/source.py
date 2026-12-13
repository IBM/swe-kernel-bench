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

"""Fused gated activation: out[..., i] = act(input[..., i]) * input[..., i + d]."""

import os

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SOURCE = r"""
// The upstream builds compile these kernels without torch's half/bfloat16
// operator restrictions, so the native device types keep their arithmetic and
// conversion operators.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_BFLOAT162_OPERATORS__

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace act_aot {

template <typename T>
__device__ __forceinline__ float to_f32(const T& x) {
  if constexpr (std::is_same_v<T, __half>) {
    return __half2float(x);
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __bfloat162float(x);
  } else {
    return static_cast<float>(x);
  }
}

template <typename T>
__device__ __forceinline__ T from_f32(float f32) {
  if constexpr (std::is_same_v<T, __half>) {
    return __float2half_rn(f32);
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __float2bfloat16(f32);
  } else {
    return static_cast<T>(f32);
  }
}

__device__ __forceinline__ float silu(const float& x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu(const float& x) {
  constexpr float kAlpha = M_SQRT1_2;
  return x * (0.5f * (1.0f + erf(x * kAlpha)));
}

__device__ __forceinline__ float gelu_tanh(const float& x) {
  constexpr float kAlpha = 0.044715f;
  constexpr float kBeta = 0.7978845608028654f;
  const float cdf = 0.5f * (1.0f + tanhf((kBeta * (x + kAlpha * x * x * x))));
  return x * cdf;
}

// 16-byte aligned vector of `vec_size` elements of type T, loaded/stored as one
// wide transaction and converted to/from float element-wise.
template <typename T, uint32_t vec_size>
struct alignas(sizeof(T) * vec_size) storage_vec_t {
  T data[vec_size];
};

template <typename T, uint32_t vec_size>
struct float_vec_t {
  float data[vec_size];

  __device__ __forceinline__ float& operator[](uint32_t i) { return data[i]; }
  __device__ __forceinline__ const float& operator[](uint32_t i) const { return data[i]; }

  __device__ __forceinline__ void cast_load(const T* ptr) {
    const auto raw = *reinterpret_cast<const storage_vec_t<T, vec_size>*>(ptr);
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) {
      data[i] = to_f32<T>(raw.data[i]);
    }
  }

  __device__ __forceinline__ void cast_store(T* ptr) const {
    storage_vec_t<T, vec_size> raw;
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) {
      raw.data[i] = from_f32<T>(data[i]);
    }
    *reinterpret_cast<storage_vec_t<T, vec_size>*>(ptr) = raw;
  }
};

template <typename T, float (*Activation)(const float&)>
__global__ void act_and_mul_kernel(T* __restrict__ out, const T* __restrict__ input, const int d) {
  constexpr uint32_t vec_size = 16 / sizeof(T);
  const int64_t token_idx = blockIdx.x;
  const int64_t thread_idx = threadIdx.x;
  const int64_t stride = blockDim.x;
  const int64_t offset = token_idx * 2 * d;

#pragma unroll 1
  for (uint32_t idx = thread_idx; idx < d / vec_size; idx += stride) {
    float_vec_t<T, vec_size> x_vec, y_vec, out_vec;
    x_vec.cast_load(input + offset + idx * vec_size);
    y_vec.cast_load(input + offset + d + idx * vec_size);
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) {
      out_vec[i] = Activation(x_vec[i]) * y_vec[i];
    }
    out_vec.cast_store(out + token_idx * d + idx * vec_size);
  }

  const int64_t remaining_offset = d - d % (stride * vec_size);
  // process the remaining elements
#pragma unroll 1
  for (int64_t idx = thread_idx; idx < d % (stride * vec_size); idx += stride) {
    float x = to_f32<T>(input[offset + remaining_offset + idx]),
          y = to_f32<T>(input[offset + remaining_offset + d + idx]);
    out[token_idx * d + remaining_offset + idx] = from_f32<T>(Activation(x) * y);
  }
}

template <float (*Activation)(const float&)>
void launch(at::Tensor& out, at::Tensor& input) {
  int d = input.size(-1) / 2;
  int64_t num_tokens = input.numel() / input.size(-1);
  dim3 grid(num_tokens);

  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));

  if (input.scalar_type() == at::ScalarType::Half) {
    using c_type = __half;
    uint32_t vec_size = 16 / sizeof(c_type);
    dim3 block(std::min(d / vec_size, 1024U));
    act_and_mul_kernel<c_type, Activation><<<grid, block, 0, stream>>>(
        static_cast<c_type*>(out.data_ptr()), static_cast<c_type*>(input.data_ptr()), d);
  } else if (input.scalar_type() == at::ScalarType::BFloat16) {
    using c_type = __nv_bfloat16;
    uint32_t vec_size = 16 / sizeof(c_type);
    dim3 block(std::min(d / vec_size, 1024U));
    act_and_mul_kernel<c_type, Activation><<<grid, block, 0, stream>>>(
        static_cast<c_type*>(out.data_ptr()), static_cast<c_type*>(input.data_ptr()), d);
  } else if (input.scalar_type() == at::ScalarType::Float) {
    using c_type = float;
    uint32_t vec_size = 16 / sizeof(c_type);
    dim3 block(std::min(d / vec_size, 1024U));
    act_and_mul_kernel<c_type, Activation><<<grid, block, 0, stream>>>(
        static_cast<c_type*>(out.data_ptr()), static_cast<c_type*>(input.data_ptr()), d);
  } else {
    TORCH_CHECK(false, "unsupported dtype for act_and_mul");
  }
}

}  // namespace act_aot

void silu_and_mul(at::Tensor& out, at::Tensor& input) {
  act_aot::launch<act_aot::silu>(out, input);
}

void gelu_and_mul(at::Tensor& out, at::Tensor& input) {
  act_aot::launch<act_aot::gelu>(out, input);
}

void gelu_tanh_and_mul(at::Tensor& out, at::Tensor& input) {
  act_aot::launch<act_aot::gelu_tanh>(out, input);
}
"""

_CPP_SOURCE = r"""
void silu_and_mul(at::Tensor& out, at::Tensor& input);
void gelu_and_mul(at::Tensor& out, at::Tensor& input);
void gelu_tanh_and_mul(at::Tensor& out, at::Tensor& input);
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = load_inline(
            name="act_and_mul_aot",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["silu_and_mul", "gelu_and_mul", "gelu_tanh_and_mul"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-use_fast_math"],
            build_directory=_build_dir(),
            verbose=False,
        )
    return _module


def _build_dir():
    path = os.path.join(
        os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_act"),
        "act_and_mul_aot",
    )
    os.makedirs(path, exist_ok=True)
    return path


def source_impl(*, input: torch.Tensor, op_name: str) -> torch.Tensor:
    module = _get_module()
    d = input.shape[-1] // 2
    out = input.new_empty(*input.shape[:-1], d)
    fn = {
        "silu": module.silu_and_mul,
        "gelu": module.gelu_and_mul,
        "gelu_tanh": module.gelu_tanh_and_mul,
    }[op_name]
    fn(out, input)
    return out
