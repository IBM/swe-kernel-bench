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

"""Llama 3.1 RoPE applied at positions given by pos_ids."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#define FLASHINFER_INLINE __forceinline__ __device__ __host__

__host__ __device__ __forceinline__ size_t get_elem_offset_impl(size_t elem_idx, size_t head_idx,
                                                               size_t feat_idx, size_t stride_n,
                                                               size_t stride_h) {
  return elem_idx * stride_n + head_idx * stride_h + feat_idx;
}

__device__ __forceinline__ void cast_elem(float& dst, const half& src) { dst = __half2float(src); }
__device__ __forceinline__ void cast_elem(half& dst, const float& src) { dst = __float2half(src); }
__device__ __forceinline__ void cast_elem(float& dst, const float& src) { dst = src; }

template <typename float_t, size_t vec_size>
struct vec_t {
  float_t data[vec_size];

  FLASHINFER_INLINE float_t& operator[](size_t i) { return data[i]; }
  FLASHINFER_INLINE const float_t& operator[](size_t i) const { return data[i]; }

  template <typename T>
  __device__ __forceinline__ void cast_load(const T* ptr) {
#pragma unroll
    for (size_t i = 0; i < vec_size; ++i) {
      cast_elem(data[i], ptr[i]);
    }
  }

  template <typename T>
  __device__ __forceinline__ void cast_store(T* ptr) const {
#pragma unroll
    for (size_t i = 0; i < vec_size; ++i) {
      cast_elem(ptr[i], data[i]);
    }
  }
};

template <uint32_t vec_size, uint32_t bdx, typename T>
__device__ __forceinline__ vec_t<float, vec_size> vec_apply_llama_rope_cos_sin(
    const T* x, const vec_t<float, vec_size>& cos, const vec_t<float, vec_size>& sin,
    const uint32_t rotary_dim = vec_size * bdx) {
  vec_t<float, vec_size> permuted_vec, vec;
  vec.cast_load(x + threadIdx.x * vec_size);

  if (threadIdx.x * vec_size < rotary_dim) {
    permuted_vec.cast_load(x + ((threadIdx.x * vec_size < rotary_dim / 2)
                                    ? threadIdx.x * vec_size + rotary_dim / 2
                                    : threadIdx.x * vec_size - rotary_dim / 2));
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) {
      vec[i] =
          vec[i] * cos[i] +
          ((threadIdx.x * vec_size < rotary_dim / 2) ? -permuted_vec[i] : permuted_vec[i]) * sin[i];
    }
  }
  return vec;
}

template <uint32_t vec_size, uint32_t bdx, typename T>
__device__ __forceinline__ vec_t<float, vec_size> vec_apply_llama_rope_cos_sin_interleave(
    const T* x, const vec_t<float, vec_size>& cos, const vec_t<float, vec_size>& sin,
    const uint32_t rotary_dim = vec_size * bdx) {
  vec_t<float, vec_size> vec, vec_before;
  vec.cast_load(x + threadIdx.x * vec_size);

  if (threadIdx.x * vec_size < rotary_dim) {
    vec_before = vec;
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) {
      vec[i] = vec[i] * cos[i] + ((i % 2 == 0) ? -vec_before[i ^ 1] : vec_before[i ^ 1]) * sin[i];
    }
  }
  return vec;
}

template <bool interleave, uint32_t head_dim, uint32_t vec_size, uint32_t bdx, typename DType,
          typename IdType>
__global__ void BatchQKApplyRotaryPosIdsKernel(
    DType* q, DType* k, DType* q_rope, DType* k_rope, IdType* __restrict__ pos_ids, uint32_t nnz,
    uint32_t num_qo_heads, uint32_t num_kv_heads, uint32_t rotary_dim, size_t q_stride_n,
    size_t q_stride_h, size_t k_stride_n, size_t k_stride_h, size_t q_rope_stride_n,
    size_t q_rope_stride_h, size_t k_rope_stride_n, size_t k_rope_stride_h, float smooth_a,
    float smooth_b, float rope_rcp_scale, float rope_rcp_theta) {
  // NOTE: q and q_rope may be the same ptr, so do k and k_rope
  uint32_t bx = blockIdx.x, tx = threadIdx.x, ty = threadIdx.y;
  const uint32_t bdy = blockDim.y;
  vec_t<float, vec_size> freq;
  if (tx * vec_size < rotary_dim) {
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) {
      if constexpr (interleave) {
        freq[i] = __powf(rope_rcp_theta, float(2 * ((tx * vec_size + i) / 2)) / float(rotary_dim));
      } else {
        freq[i] = __powf(rope_rcp_theta,
                         float(2 * ((tx * vec_size + i) % (rotary_dim / 2))) / float(rotary_dim));
      }

      float smooth = freq[i] * smooth_a + smooth_b;
      smooth = max(0.0f, min(1.0f, smooth));  // clamp to [0, 1]
      freq[i] = (1 - smooth) * (freq[i] * rope_rcp_scale) + smooth * freq[i];
    }
  }

  vec_t<float, vec_size> cos, sin;

  if (bx * bdy + ty < nnz) {
    const uint32_t idx = bx * bdy + ty;
    const IdType pos = pos_ids[idx];

    if (tx * vec_size < rotary_dim) {
#pragma unroll
      for (uint32_t i = 0; i < vec_size; ++i) {
        float embed = float(pos) * freq[i];
        __sincosf(embed, &sin[i], &cos[i]);
      }
    }

#pragma unroll 1
    for (uint32_t qo_head_idx = 0; qo_head_idx < num_qo_heads; ++qo_head_idx) {
      DType* q_ptr = q + get_elem_offset_impl(idx, qo_head_idx, 0, q_stride_n, q_stride_h);
      DType* q_rope_ptr =
          q_rope + get_elem_offset_impl(idx, qo_head_idx, 0, q_rope_stride_n, q_rope_stride_h);
      vec_t<float, vec_size> q_vec;
      if constexpr (interleave) {
        q_vec = vec_apply_llama_rope_cos_sin_interleave<vec_size, bdx>(q_ptr, cos, sin, rotary_dim);
      } else {
        q_vec = vec_apply_llama_rope_cos_sin<vec_size, bdx>(q_ptr, cos, sin, rotary_dim);
      }
      q_vec.cast_store(q_rope_ptr + tx * vec_size);
    }

#pragma unroll 1
    for (uint32_t kv_head_idx = 0; kv_head_idx < num_kv_heads; ++kv_head_idx) {
      DType* k_ptr = k + get_elem_offset_impl(idx, kv_head_idx, 0, k_stride_n, k_stride_h);
      DType* k_rope_ptr =
          k_rope + get_elem_offset_impl(idx, kv_head_idx, 0, k_rope_stride_n, k_rope_stride_h);
      vec_t<float, vec_size> k_vec;
      if constexpr (interleave) {
        k_vec = vec_apply_llama_rope_cos_sin_interleave<vec_size, bdx>(k_ptr, cos, sin, rotary_dim);
      } else {
        k_vec = vec_apply_llama_rope_cos_sin<vec_size, bdx>(k_ptr, cos, sin, rotary_dim);
      }
      k_vec.cast_store(k_rope_ptr + tx * vec_size);
    }
  }
}

#define DISPATCH_INTERLEAVE(interleave, INTERLEAVE, ...) \
  if (interleave) {                                      \
    const bool INTERLEAVE = true;                        \
    __VA_ARGS__                                          \
  } else {                                               \
    const bool INTERLEAVE = false;                       \
    __VA_ARGS__                                          \
  }

#define DISPATCH_HEAD_DIM(head_dim, HEAD_DIM, ...)                 \
  switch (head_dim) {                                              \
    case 64: {                                                     \
      constexpr uint32_t HEAD_DIM = 64;                            \
      __VA_ARGS__                                                  \
      break;                                                       \
    }                                                              \
    case 128: {                                                    \
      constexpr uint32_t HEAD_DIM = 128;                           \
      __VA_ARGS__                                                  \
      break;                                                       \
    }                                                              \
    case 256: {                                                    \
      constexpr uint32_t HEAD_DIM = 256;                           \
      __VA_ARGS__                                                  \
      break;                                                       \
    }                                                              \
    default: {                                                     \
      TORCH_CHECK(false, "Unsupported head_dim: ", head_dim);      \
    }                                                              \
  }

template <typename DType, typename IdType>
void BatchQKApplyLlama31RotaryPosIds(
    DType* q, DType* k, DType* q_rope, DType* k_rope, IdType* pos_ids, uint32_t nnz,
    uint32_t num_qo_heads, uint32_t num_kv_heads, uint32_t rotary_dim, uint32_t head_dim,
    size_t q_stride_n, size_t q_stride_h, size_t k_stride_n, size_t k_stride_h,
    size_t q_rope_stride_n, size_t q_rope_stride_h, size_t k_rope_stride_n, size_t k_rope_stride_h,
    bool interleave, float rope_scale, float rope_theta, float low_freq_factor,
    float high_freq_factor, float old_context_length, cudaStream_t stream) {
  float rope_rcp_scale = 1.0f / rope_scale;
  float rope_rcp_theta = 1.0f / rope_theta;
  float smooth_a = old_context_length / (2 * M_PI * high_freq_factor - 2 * M_PI * low_freq_factor);
  float smooth_b = -1.0f / (high_freq_factor / low_freq_factor - 1.0f);

  DISPATCH_INTERLEAVE(interleave, INTERLEAVE, {
    DISPATCH_HEAD_DIM(head_dim, HEAD_DIM, {
      constexpr uint32_t vec_size =
          std::max<size_t>(16 / sizeof(DType), HEAD_DIM / 32);
      constexpr uint32_t bdx = HEAD_DIM / vec_size;
      uint32_t num_threads = std::max<uint32_t>(128U, bdx);
      uint32_t bdy = num_threads / bdx;
      dim3 nblks((nnz + bdy - 1) / bdy);
      dim3 nthrs(bdx, bdy);
      auto kernel =
          BatchQKApplyRotaryPosIdsKernel<INTERLEAVE, HEAD_DIM, vec_size, bdx, DType, IdType>;
      kernel<<<nblks, nthrs, 0, stream>>>(
          q, k, q_rope, k_rope, pos_ids, nnz, num_qo_heads, num_kv_heads, rotary_dim, q_stride_n,
          q_stride_h, k_stride_n, k_stride_h, q_rope_stride_n, q_rope_stride_h, k_rope_stride_n,
          k_rope_stride_h, smooth_a, smooth_b, rope_rcp_scale, rope_rcp_theta);
    });
  });
}

std::vector<torch::Tensor> apply_llama31_rope_pos_ids(torch::Tensor q, torch::Tensor k,
                                                      torch::Tensor pos_ids, int64_t rotary_dim,
                                                      bool interleave, double rope_scale,
                                                      double rope_theta, double low_freq_factor,
                                                      double high_freq_factor,
                                                      double old_context_length) {
  auto q_rope = torch::empty_like(q);
  auto k_rope = torch::empty_like(k);

  unsigned int num_qo_heads = q.size(1);
  unsigned int num_kv_heads = k.size(1);
  unsigned int head_dim = q.size(2);
  unsigned int nnz = q.size(0);

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index());

  BatchQKApplyLlama31RotaryPosIds<half, int32_t>(
      static_cast<half*>(q.data_ptr()), static_cast<half*>(k.data_ptr()),
      static_cast<half*>(q_rope.data_ptr()), static_cast<half*>(k_rope.data_ptr()),
      static_cast<int32_t*>(pos_ids.data_ptr()), nnz, num_qo_heads, num_kv_heads,
      (unsigned int)rotary_dim, head_dim, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
      q_rope.stride(0), q_rope.stride(1), k_rope.stride(0), k_rope.stride(1), interleave,
      (float)rope_scale, (float)rope_theta, (float)low_freq_factor, (float)high_freq_factor,
      (float)old_context_length, stream);

  return {q_rope, k_rope};
}
"""

_CPP_DECL = r"""
#include <torch/extension.h>
#include <vector>
std::vector<torch::Tensor> apply_llama31_rope_pos_ids(torch::Tensor q, torch::Tensor k,
                                                      torch::Tensor pos_ids, int64_t rotary_dim,
                                                      bool interleave, double rope_scale,
                                                      double rope_theta, double low_freq_factor,
                                                      double high_freq_factor,
                                                      double old_context_length);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="rope_pos_ids_source",
            cpp_sources=_CPP_DECL,
            cuda_sources=_CUDA_SRC,
            functions=["apply_llama31_rope_pos_ids"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _MODULE


def source_impl(
    *,
    q,
    k,
    pos_ids,
    rotary_dim,
    interleave,
    rope_scale,
    rope_theta,
    low_freq_factor,
    high_freq_factor,
    old_context_length,
):
    mod = _get_module()
    q_rope, k_rope = mod.apply_llama31_rope_pos_ids(
        q,
        k,
        pos_ids,
        int(rotary_dim),
        bool(interleave),
        float(rope_scale),
        float(rope_theta),
        float(low_freq_factor),
        float(high_freq_factor),
        float(old_context_length),
    )
    return q_rope, k_rope
