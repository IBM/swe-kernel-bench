# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Batched gather-matvec (BGMV) shrink CUDA kernel.

`Y[b, y_offset + j] += scale * dot(X[b, :], W[indicies[b], layer_idx, j, :])`
for the `feat_in >= feat_out` case: double-buffered `cuda::memcpy_async` tiles of
X and W into shared memory, vectorized loads, warp shuffle reduction plus a
shared cross-warp reduction, float accumulation.
"""

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = r"""

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cuda/pipeline>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

#ifndef VEC_DTYPES_CUH_
#define VEC_DTYPES_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifdef FLASHINFER_USE_FP8
#include <cuda_fp8.h>
#endif
#include <cuda_runtime.h>

#include <type_traits>

#define FLASHINFER_INLINE \
  inline __attribute__((always_inline)) __device__ __host__

template <typename float_t, size_t vec_size>
struct vec_t {
  FLASHINFER_INLINE float_t &operator[](size_t i);
  FLASHINFER_INLINE const float_t &operator[](size_t i) const;
  FLASHINFER_INLINE void fill(float_t val);
  FLASHINFER_INLINE void load(const float_t *ptr);
  FLASHINFER_INLINE void store(float_t *ptr) const;
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, vec_size> &src);
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr);
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const;
  FLASHINFER_INLINE static void memcpy(float_t *dst, const float_t *src);
};

template <typename src_float_t, typename tgt_float_t, size_t vec_size>
FLASHINFER_INLINE void cast_from_impl(const vec_t<src_float_t, vec_size> &src,
                                      vec_t<tgt_float_t, vec_size> &dst) {
#pragma unroll
  for (size_t i = 0; i < vec_size; ++i) {
    dst[i] = tgt_float_t(src[i]);
  }
}

template <typename src_float_t, typename tgt_float_t, size_t vec_size>
FLASHINFER_INLINE void cast_load_impl(const src_float_t *src_ptr,
                                      vec_t<tgt_float_t, vec_size> &dst) {
  if constexpr (std::is_same<src_float_t, tgt_float_t>::value) {
    dst.load(src_ptr);
  } else {
    vec_t<src_float_t, vec_size> tmp;
    tmp.load(src_ptr);
    dst.cast_from(tmp);
  }
}

template <typename src_float_t, typename tgt_float_t, size_t vec_size>
FLASHINFER_INLINE void cast_store_impl(const vec_t<src_float_t, vec_size> &src,
                                       tgt_float_t *dst_ptr) {
  if constexpr (std::is_same<src_float_t, tgt_float_t>::value) {
    src.store(dst_ptr);
  } else {
    vec_t<tgt_float_t, vec_size> tmp;
    tmp.cast_from(src);
    tmp.store(dst_ptr);
  }
}


/******************* vec_t<half> *******************/

// half x 1
template <>
struct vec_t<half, 1> {
  half data;

  FLASHINFER_INLINE half &operator[](size_t i) { return ((half *)(&data))[i]; }
  FLASHINFER_INLINE const half &operator[](size_t i) const {
    return ((const half *)(&data))[i];
  }
  FLASHINFER_INLINE void fill(half val);
  FLASHINFER_INLINE void load(const half *ptr);
  FLASHINFER_INLINE void store(half *ptr) const;
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, 1> &src) {
    cast_from_impl(src, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr) {
    cast_load_impl(ptr, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const {
    cast_store_impl(*this, ptr);
  }

  FLASHINFER_INLINE static void memcpy(half *dst, const half *src);
};

FLASHINFER_INLINE void vec_t<half, 1>::fill(half val) { data = val; }

FLASHINFER_INLINE void vec_t<half, 1>::load(const half *ptr) { data = *ptr; }

FLASHINFER_INLINE void vec_t<half, 1>::store(half *ptr) const { *ptr = data; }

FLASHINFER_INLINE void vec_t<half, 1>::memcpy(half *dst, const half *src) {
  *dst = *src;
}

// half x 2
template <>
struct vec_t<half, 2> {
  half2 data;

  FLASHINFER_INLINE half &operator[](size_t i) { return ((half *)(&data))[i]; }
  FLASHINFER_INLINE const half &operator[](size_t i) const {
    return ((const half *)(&data))[i];
  }
  FLASHINFER_INLINE void fill(half val);
  FLASHINFER_INLINE void load(const half *ptr);
  FLASHINFER_INLINE void store(half *ptr) const;
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, 2> &src) {
    cast_from_impl(src, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr) {
    cast_load_impl(ptr, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const {
    cast_store_impl(*this, ptr);
  }

  FLASHINFER_INLINE static void memcpy(half *dst, const half *src);
};

FLASHINFER_INLINE void vec_t<half, 2>::fill(half val) {
  data = make_half2(val, val);
}

FLASHINFER_INLINE void vec_t<half, 2>::load(const half *ptr) {
  data = *((half2 *)ptr);
}

FLASHINFER_INLINE void vec_t<half, 2>::store(half *ptr) const {
  *((half2 *)ptr) = data;
}

FLASHINFER_INLINE void vec_t<half, 2>::memcpy(half *dst, const half *src) {
  *((half2 *)dst) = *((half2 *)src);
}

// half x 4

template <>
struct vec_t<half, 4> {
  uint2 data;

  FLASHINFER_INLINE half &operator[](size_t i) { return ((half *)(&data))[i]; }
  FLASHINFER_INLINE const half &operator[](size_t i) const {
    return ((const half *)(&data))[i];
  }
  FLASHINFER_INLINE void fill(half val);
  FLASHINFER_INLINE void load(const half *ptr);
  FLASHINFER_INLINE void store(half *ptr) const;
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, 4> &src) {
    cast_from_impl(src, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr) {
    cast_load_impl(ptr, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const {
    cast_store_impl(*this, ptr);
  }

  FLASHINFER_INLINE static void memcpy(half *dst, const half *src);
};

FLASHINFER_INLINE void vec_t<half, 4>::fill(half val) {
  *(half2 *)(&data.x) = make_half2(val, val);
  *(half2 *)(&data.y) = make_half2(val, val);
}

FLASHINFER_INLINE void vec_t<half, 4>::load(const half *ptr) {
  data = *((uint2 *)ptr);
}

FLASHINFER_INLINE void vec_t<half, 4>::store(half *ptr) const {
  *((uint2 *)ptr) = data;
}

FLASHINFER_INLINE void vec_t<half, 4>::memcpy(half *dst, const half *src) {
  *((uint2 *)dst) = *((uint2 *)src);
}

// half x 8 or more

template <size_t vec_size>
struct vec_t<half, vec_size> {
  uint4 data[vec_size / 8];
  FLASHINFER_INLINE half &operator[](size_t i) { return ((half *)data)[i]; }
  FLASHINFER_INLINE const half &operator[](size_t i) const {
    return ((const half *)data)[i];
  }
  FLASHINFER_INLINE void fill(half val) {
#pragma unroll
    for (size_t i = 0; i < vec_size; ++i) {
      *(half2 *)(&(data[i].x)) = make_half2(val, val);
      *(half2 *)(&(data[i].y)) = make_half2(val, val);
      *(half2 *)(&(data[i].z)) = make_half2(val, val);
      *(half2 *)(&(data[i].w)) = make_half2(val, val);
    }
  }
  FLASHINFER_INLINE void load(const half *ptr) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      data[i] = ((uint4 *)ptr)[i];
    }
  }
  FLASHINFER_INLINE void store(half *ptr) const {
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      ((uint4 *)ptr)[i] = data[i];
    }
  }
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, vec_size> &src) {
    cast_from_impl(src, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr) {
    cast_load_impl(ptr, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const {
    cast_store_impl(*this, ptr);
  }

  FLASHINFER_INLINE static void memcpy(half *dst, const half *src) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      ((uint4 *)dst)[i] = ((uint4 *)src)[i];
    }
  }
};

/******************* vec_t<nv_bfloat16> *******************/

// nv_bfloat16 x 1
template <>
struct vec_t<nv_bfloat16, 1> {
  nv_bfloat16 data;

  FLASHINFER_INLINE nv_bfloat16 &operator[](size_t i) {
    return ((nv_bfloat16 *)(&data))[i];
  }
  FLASHINFER_INLINE const nv_bfloat16 &operator[](size_t i) const {
    return ((const nv_bfloat16 *)(&data))[i];
  }
  FLASHINFER_INLINE void fill(nv_bfloat16 val);
  FLASHINFER_INLINE void load(const nv_bfloat16 *ptr);
  FLASHINFER_INLINE void store(nv_bfloat16 *ptr) const;
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, 1> &src) {
    cast_from_impl(src, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr) {
    cast_load_impl(ptr, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const {
    cast_store_impl(*this, ptr);
  }

  FLASHINFER_INLINE static void memcpy(nv_bfloat16 *dst,
                                       const nv_bfloat16 *src);
};

FLASHINFER_INLINE void vec_t<nv_bfloat16, 1>::fill(nv_bfloat16 val) {
  data = val;
}

FLASHINFER_INLINE void vec_t<nv_bfloat16, 1>::load(const nv_bfloat16 *ptr) {
  data = *ptr;
}

FLASHINFER_INLINE void vec_t<nv_bfloat16, 1>::store(nv_bfloat16 *ptr) const {
  *ptr = data;
}

FLASHINFER_INLINE void vec_t<nv_bfloat16, 1>::memcpy(nv_bfloat16 *dst,
                                                     const nv_bfloat16 *src) {
  *dst = *src;
}

// nv_bfloat16 x 2
template <>
struct vec_t<nv_bfloat16, 2> {
  nv_bfloat162 data;

  FLASHINFER_INLINE nv_bfloat16 &operator[](size_t i) {
    return ((nv_bfloat16 *)(&data))[i];
  }
  FLASHINFER_INLINE const nv_bfloat16 &operator[](size_t i) const {
    return ((const nv_bfloat16 *)(&data))[i];
  }
  FLASHINFER_INLINE void fill(nv_bfloat16 val);
  FLASHINFER_INLINE void load(const nv_bfloat16 *ptr);
  FLASHINFER_INLINE void store(nv_bfloat16 *ptr) const;
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, 2> &src) {
    cast_from_impl(src, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr) {
    cast_load_impl(ptr, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const {
    cast_store_impl(*this, ptr);
  }

  FLASHINFER_INLINE static void memcpy(nv_bfloat16 *dst,
                                       const nv_bfloat16 *src);
};

FLASHINFER_INLINE void vec_t<nv_bfloat16, 2>::fill(nv_bfloat16 val) {
  data = make_bfloat162(val, val);
}

FLASHINFER_INLINE void vec_t<nv_bfloat16, 2>::load(const nv_bfloat16 *ptr) {
  data = *((nv_bfloat162 *)ptr);
}

FLASHINFER_INLINE void vec_t<nv_bfloat16, 2>::store(nv_bfloat16 *ptr) const {
  *((nv_bfloat162 *)ptr) = data;
}

FLASHINFER_INLINE void vec_t<nv_bfloat16, 2>::memcpy(nv_bfloat16 *dst,
                                                     const nv_bfloat16 *src) {
  *((nv_bfloat162 *)dst) = *((nv_bfloat162 *)src);
}

// nv_bfloat16 x 4

template <>
struct vec_t<nv_bfloat16, 4> {
  uint2 data;

  FLASHINFER_INLINE nv_bfloat16 &operator[](size_t i) {
    return ((nv_bfloat16 *)(&data))[i];
  }
  FLASHINFER_INLINE const nv_bfloat16 &operator[](size_t i) const {
    return ((const nv_bfloat16 *)(&data))[i];
  }
  FLASHINFER_INLINE void fill(nv_bfloat16 val);
  FLASHINFER_INLINE void load(const nv_bfloat16 *ptr);
  FLASHINFER_INLINE void store(nv_bfloat16 *ptr) const;
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, 4> &src) {
    cast_from_impl(src, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr) {
    cast_load_impl(ptr, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const {
    cast_store_impl(*this, ptr);
  }

  FLASHINFER_INLINE static void memcpy(nv_bfloat16 *dst,
                                       const nv_bfloat16 *src);
};

FLASHINFER_INLINE void vec_t<nv_bfloat16, 4>::fill(nv_bfloat16 val) {
  *(nv_bfloat162 *)(&data.x) = make_bfloat162(val, val);
  *(nv_bfloat162 *)(&data.y) = make_bfloat162(val, val);
}

FLASHINFER_INLINE void vec_t<nv_bfloat16, 4>::load(const nv_bfloat16 *ptr) {
  data = *((uint2 *)ptr);
}

FLASHINFER_INLINE void vec_t<nv_bfloat16, 4>::store(nv_bfloat16 *ptr) const {
  *((uint2 *)ptr) = data;
}

FLASHINFER_INLINE void vec_t<nv_bfloat16, 4>::memcpy(nv_bfloat16 *dst,
                                                     const nv_bfloat16 *src) {
  *((uint2 *)dst) = *((uint2 *)src);
}

// nv_bfloat16 x 8 or more

template <size_t vec_size>
struct vec_t<nv_bfloat16, vec_size> {
  uint4 data[vec_size / 8];

  FLASHINFER_INLINE nv_bfloat16 &operator[](size_t i) {
    return ((nv_bfloat16 *)data)[i];
  }
  FLASHINFER_INLINE const nv_bfloat16 &operator[](size_t i) const {
    return ((const nv_bfloat16 *)data)[i];
  }
  FLASHINFER_INLINE void fill(nv_bfloat16 val) {
#pragma unoll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      *(nv_bfloat162 *)(&(data[i].x)) = make_bfloat162(val, val);
      *(nv_bfloat162 *)(&(data[i].y)) = make_bfloat162(val, val);
      *(nv_bfloat162 *)(&(data[i].z)) = make_bfloat162(val, val);
      *(nv_bfloat162 *)(&(data[i].w)) = make_bfloat162(val, val);
    }
  }
  FLASHINFER_INLINE void load(const nv_bfloat16 *ptr) {
#pragma unoll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      data[i] = ((uint4 *)ptr)[i];
    }
  }
  FLASHINFER_INLINE void store(nv_bfloat16 *ptr) const {
#pragma unoll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      ((uint4 *)ptr)[i] = data[i];
    }
  }
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, vec_size> &src) {
    cast_from_impl(src, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr) {
    cast_load_impl(ptr, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const {
    cast_store_impl(*this, ptr);
  }

  FLASHINFER_INLINE static void memcpy(nv_bfloat16 *dst,
                                       const nv_bfloat16 *src) {
#pragma unoll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      ((uint4 *)dst)[i] = ((uint4 *)src)[i];
    }
  }
};

/******************* vec_t<float> *******************/

// float x 1

template <>
struct vec_t<float, 1> {
  float data;

  FLASHINFER_INLINE float &operator[](size_t i) {
    return ((float *)(&data))[i];
  }
  FLASHINFER_INLINE const float &operator[](size_t i) const {
    return ((const float *)(&data))[i];
  }
  FLASHINFER_INLINE void fill(float val);
  FLASHINFER_INLINE void load(const float *ptr);
  FLASHINFER_INLINE void store(float *ptr) const;
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, 1> &src) {
    cast_from_impl(src, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr) {
    cast_load_impl(ptr, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const {
    cast_store_impl(*this, ptr);
  }

  FLASHINFER_INLINE static void memcpy(float *dst, const float *src);
};

FLASHINFER_INLINE void vec_t<float, 1>::fill(float val) { data = val; }

FLASHINFER_INLINE void vec_t<float, 1>::load(const float *ptr) { data = *ptr; }

FLASHINFER_INLINE void vec_t<float, 1>::store(float *ptr) const { *ptr = data; }

FLASHINFER_INLINE void vec_t<float, 1>::memcpy(float *dst, const float *src) {
  *dst = *src;
}

// float x 2

template <>
struct vec_t<float, 2> {
  float2 data;

  FLASHINFER_INLINE float &operator[](size_t i) {
    return ((float *)(&data))[i];
  }
  FLASHINFER_INLINE const float &operator[](size_t i) const {
    return ((const float *)(&data))[i];
  }
  FLASHINFER_INLINE void fill(float val);
  FLASHINFER_INLINE void load(const float *ptr);
  FLASHINFER_INLINE void store(float *ptr) const;
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, 2> &src) {
    cast_from_impl(src, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr) {
    cast_load_impl(ptr, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const {
    cast_store_impl(*this, ptr);
  }
  FLASHINFER_INLINE static void memcpy(float *dst, const float *src);
};

FLASHINFER_INLINE void vec_t<float, 2>::fill(float val) {
  data = make_float2(val, val);
}

FLASHINFER_INLINE void vec_t<float, 2>::load(const float *ptr) {
  data = *((float2 *)ptr);
}

FLASHINFER_INLINE void vec_t<float, 2>::store(float *ptr) const {
  *((float2 *)ptr) = data;
}

FLASHINFER_INLINE void vec_t<float, 2>::memcpy(float *dst, const float *src) {
  *((float2 *)dst) = *((float2 *)src);
}

// float x 4 or more
template <size_t vec_size>
struct vec_t<float, vec_size> {
  float4 data[vec_size / 4];

  FLASHINFER_INLINE float &operator[](size_t i) { return ((float *)(data))[i]; }
  FLASHINFER_INLINE const float &operator[](size_t i) const {
    return ((const float *)(data))[i];
  }
  FLASHINFER_INLINE void fill(float val) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      data[i] = make_float4(val, val, val, val);
    }
  }
  FLASHINFER_INLINE void load(const float *ptr) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      data[i] = ((float4 *)ptr)[i];
    }
  }
  FLASHINFER_INLINE void store(float *ptr) const {
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      ((float4 *)ptr)[i] = data[i];
    }
  }
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, vec_size> &src) {
    cast_from_impl(src, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T *ptr) {
    cast_load_impl(ptr, *this);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T *ptr) const {
    cast_store_impl(*this, ptr);
  }
  FLASHINFER_INLINE static void memcpy(float *dst, const float *src) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      ((float4 *)dst)[i] = ((float4 *)src)[i];
    }
  }
};

#endif  // VEC_DTYPES_CUH_


namespace cg = cooperative_groups;

// nthrs = (32, 4)
template <int feat_in, int feat_out, size_t vec_size, size_t X_copy_size,
          size_t W_copy_size, int tx, int ty, int tz, typename in_T,
          typename out_T, typename W_T>
__global__ void
bgmv_shrink_kernel(out_T *__restrict__ Y, const in_T *__restrict__ X,
                   const W_T *__restrict__ W,
                   const int64_t *__restrict__ indicies, int64_t y_offset,
                   int64_t full_y_size, int64_t num_layers, int64_t layer_idx,
                   float scale) {
  size_t batch_idx = blockIdx.y;
  int64_t idx = indicies[batch_idx] * num_layers + layer_idx;
  if (idx < 0) {
    return;
  }

  auto block = cg::this_thread_block();
  size_t j = blockIdx.x;
  constexpr size_t num_pipeline_stages = 2;
  constexpr size_t tile_size = tx * ty * vec_size;
  __shared__ W_T W_shared[num_pipeline_stages * tile_size];
  __shared__ in_T X_shared[num_pipeline_stages * tile_size];
  __shared__ float y_warpwise[ty];

  size_t W_shared_offset[num_pipeline_stages] = {0U, 1U * tile_size};
  size_t X_shared_offset[num_pipeline_stages] = {0U, 1U * tile_size};
  auto pipe = cuda::make_pipeline();

  // pipeline load W/X and compute WX;
  pipe.producer_acquire();
  cuda::memcpy_async(W_shared + (threadIdx.y * tx + threadIdx.x) * vec_size,
                     W + (idx * feat_out + j) * feat_in +
                         (threadIdx.y * tx + threadIdx.x) * vec_size,
                     cuda::aligned_size_t<W_copy_size>(W_copy_size), pipe);
  cuda::memcpy_async(X_shared + (threadIdx.y * tx + threadIdx.x) * vec_size,
                     X + (batch_idx * feat_in) +
                         (threadIdx.y * tx + threadIdx.x) * vec_size,
                     cuda::aligned_size_t<X_copy_size>(X_copy_size), pipe);
  pipe.producer_commit();
  size_t copy_idx, compute_idx;
  float y = 0.f;
  vec_t<in_T, vec_size> x_vec;
  vec_t<W_T, vec_size> w_vec;
  size_t tile_idx;

#pragma unroll
  for (tile_idx = 1; tile_idx < (feat_in + tile_size - 1) / tile_size;
       ++tile_idx) {
    copy_idx = tile_idx % num_pipeline_stages;
    // pipeline stage: async copy W fragment
    pipe.producer_acquire();
    if (tile_idx * tile_size + threadIdx.y * tx * vec_size < feat_in) {
      cuda::memcpy_async(W_shared + W_shared_offset[copy_idx] +
                             (threadIdx.y * tx + threadIdx.x) * vec_size,
                         W + (idx * feat_out + j) * feat_in +
                             tile_idx * tile_size +
                             (threadIdx.y * tx + threadIdx.x) * vec_size,
                         cuda::aligned_size_t<W_copy_size>(W_copy_size), pipe);
      cuda::memcpy_async(X_shared + X_shared_offset[copy_idx] +
                             (threadIdx.y * tx + threadIdx.x) * vec_size,
                         X + (batch_idx * feat_in) + tile_idx * tile_size +
                             (threadIdx.y * tx + threadIdx.x) * vec_size,
                         cuda::aligned_size_t<X_copy_size>(X_copy_size), pipe);
    }
    pipe.producer_commit();

    compute_idx = (tile_idx - 1) % num_pipeline_stages;
    // pipeline stage: compute WX
    pipe.consumer_wait();
    block.sync();
    x_vec.load(X_shared + X_shared_offset[compute_idx] +
               (threadIdx.y * tx + threadIdx.x) * vec_size);
    w_vec.load(W_shared + W_shared_offset[compute_idx] +
               (threadIdx.y * tx + threadIdx.x) * vec_size);
    float sum = 0.f;
#pragma unroll
    for (size_t i = 0; i < vec_size; ++i) {
      sum += float(w_vec[i]) * float(x_vec[i]) * scale;
    }
#pragma unroll
    for (size_t offset = tx / 2; offset > 0; offset /= 2) {
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    y_warpwise[threadIdx.y] = sum;
    block.sync();
#pragma unroll
    for (size_t i = 0; i < ty; ++i) {
      y += y_warpwise[i];
    }

    block.sync();
    pipe.consumer_release();
  }

  compute_idx = (tile_idx - 1) % num_pipeline_stages;
  // final pipeline stage
  pipe.consumer_wait();
  block.sync();
  x_vec.load(X_shared + X_shared_offset[compute_idx] +
             (threadIdx.y * tx + threadIdx.x) * vec_size);
  w_vec.load(W_shared + W_shared_offset[compute_idx] +
             (threadIdx.y * tx + threadIdx.x) * vec_size);
  float sum = 0.f;
#pragma unroll
  for (size_t i = 0; i < vec_size; ++i) {
    sum += float(w_vec[i]) * float(x_vec[i]) * scale;
  }
#pragma unroll
  for (size_t offset = tx / 2; offset > 0; offset /= 2) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  y_warpwise[threadIdx.y] =
      ((tile_idx - 1) * tile_size + threadIdx.y * tx * vec_size < feat_in)
          ? sum
          : 0.f;
  block.sync();
#pragma unroll
  for (size_t i = 0; i < ty; ++i) {
    y += y_warpwise[i];
  }

  block.sync();
  pipe.consumer_release();

  // write Y;
  if (block.thread_rank() == 0) {
    Y[batch_idx * full_y_size + y_offset + j] += static_cast<out_T>(y);
  }
}


template <int feat_in, int feat_out, typename in_T, typename out_T,
          typename W_T>
void bgmv_kernel(out_T *__restrict__ Y, const in_T *__restrict__ X,
                 const W_T *__restrict__ W,
                 const int64_t *__restrict__ indicies, int64_t y_offset,
                 int64_t full_y_size, int64_t batch_size, int64_t num_layers,
                 int64_t layer_idx, float scale) {
  constexpr size_t vec_size = 8;
  constexpr int tz = 4;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  {
    static_assert(feat_in % (vec_size * 32) == 0 ||
                  feat_in % (vec_size * 16) == 0 ||
                  feat_in % (vec_size * 8) == 0);

    if constexpr (feat_in % (vec_size * 32) == 0) {
      constexpr int tx = 32;
      constexpr int ty = 4;

      dim3 nblks(feat_out, batch_size);
      dim3 nthrs(tx, ty);

      bgmv_shrink_kernel<feat_in, feat_out, vec_size, vec_size * sizeof(in_T),
                         vec_size * sizeof(W_T), tx, ty, tz>
          <<<nblks, nthrs, 0, stream>>>(Y, X, W, indicies, y_offset,
                                        full_y_size, num_layers, layer_idx,
                                        scale);
    } else if constexpr (feat_in % (vec_size / 2 * 32) == 0) {
      constexpr int tx = 32;
      constexpr int ty = 4;

      dim3 nblks(feat_out, batch_size);
      dim3 nthrs(tx, ty);

      bgmv_shrink_kernel<feat_in, feat_out, vec_size / 2,
                         vec_size * sizeof(in_T) / 2,
                         vec_size * sizeof(W_T) / 2, tx, ty, tz>
          <<<nblks, nthrs, 0, stream>>>(Y, X, W, indicies, y_offset,
                                        full_y_size, num_layers, layer_idx,
                                        scale);
    } else if constexpr (feat_in % (vec_size / 2 * 16) == 0) {
      constexpr int tx = 16;
      constexpr int ty = 4;

      dim3 nblks(feat_out, batch_size);
      dim3 nthrs(tx, ty);

      bgmv_shrink_kernel<feat_in, feat_out, vec_size / 2,
                         vec_size * sizeof(in_T) / 2,
                         vec_size * sizeof(W_T) / 2, tx, ty, tz>
          <<<nblks, nthrs, 0, stream>>>(Y, X, W, indicies, y_offset,
                                        full_y_size, num_layers, layer_idx,
                                        scale);
    }
  }
}



namespace {

inline constexpr uint32_t pack_u16(uint16_t a, uint16_t b) {
  return (uint32_t(a) << 16) | uint32_t(b);
}

#define FOR_BGMV_FEAT_IN(f, in_T, out_T, W_T, feat_out) \
    f(in_T, out_T, W_T, 1280,  feat_out) \
    f(in_T, out_T, W_T, 2752,  feat_out) \
    f(in_T, out_T, W_T, 4096,  feat_out) \
    f(in_T, out_T, W_T, 11008, feat_out) \
    f(in_T, out_T, W_T, 13824, feat_out) \
    f(in_T, out_T, W_T, 32000, feat_out)

#define FOR_BGMV_SHRINK(f, in_T, out_T, W_T) \
    FOR_BGMV_FEAT_IN(f, in_T, out_T, W_T, 8)  \
    FOR_BGMV_FEAT_IN(f, in_T, out_T, W_T, 16) \
    FOR_BGMV_FEAT_IN(f, in_T, out_T, W_T, 64)

template <typename in_T, typename out_T, typename W_T>
inline bool launch_bgmv_kernel(out_T *Y, const in_T *X, const W_T *W,
                               const int64_t *lora_indices,
                               uint16_t in_features, uint16_t out_features,
                               int64_t y_offset, int64_t full_y_size,
                               int64_t batch_size, int64_t num_layers,
                               int64_t layer_idx, float scale) {
  switch (pack_u16(in_features, out_features)) {
#define CASE_ONESIDE(_in_T, _out_T, _W_T, feat_in, feat_out)                   \
  case pack_u16(feat_in, feat_out):                                            \
    bgmv_kernel<feat_in, feat_out>(Y, X, W, lora_indices, y_offset,            \
                                   full_y_size, batch_size, num_layers,        \
                                   layer_idx, scale);                          \
    break;

    FOR_BGMV_SHRINK(CASE_ONESIDE, in_T, out_T, W_T)
#undef CASE_ONESIDE
  default:
    return false;
  }

  return true;
}

}  // namespace

void dispatch_bgmv(torch::Tensor y, torch::Tensor x, torch::Tensor w,
                   torch::Tensor indicies, int64_t layer_idx, double scale) {
  TORCH_CHECK(y.is_cuda() && x.is_cuda() && w.is_cuda() && indicies.is_cuda());
  TORCH_CHECK(y.is_contiguous() && x.is_contiguous() && w.is_contiguous() &&
              indicies.is_contiguous());
  TORCH_CHECK(y.dim() == 2 && x.dim() == 2 && w.dim() == 4 &&
              indicies.dim() == 1);

  int64_t B = x.size(0);
  int64_t h_in = x.size(1);
  int64_t h_out = y.size(1);
  int64_t num_layers = w.size(1);
  TORCH_CHECK(w.size(3) == h_in);
  TORCH_CHECK(w.size(2) == h_out);
  TORCH_CHECK(indicies.size(0) == B);
  TORCH_CHECK(y.size(0) == B);
  TORCH_CHECK(y.scalar_type() == at::ScalarType::Float);

  bool ok = false;
  if (h_in < 65536 && h_out < 65536) {
    switch (x.scalar_type()) {
    case at::ScalarType::Half:
      switch (w.scalar_type()) {
      case at::ScalarType::Half:
        ok = launch_bgmv_kernel(static_cast<float *>(y.data_ptr()),
                                static_cast<nv_half *>(x.data_ptr()),
                                static_cast<nv_half *>(w.data_ptr()),
                                indicies.data_ptr<int64_t>(), h_in, h_out, 0,
                                h_out, B, num_layers, layer_idx,
                                static_cast<float>(scale));
        break;
      case at::ScalarType::BFloat16:
        ok = launch_bgmv_kernel(static_cast<float *>(y.data_ptr()),
                                static_cast<nv_half *>(x.data_ptr()),
                                static_cast<nv_bfloat16 *>(w.data_ptr()),
                                indicies.data_ptr<int64_t>(), h_in, h_out, 0,
                                h_out, B, num_layers, layer_idx,
                                static_cast<float>(scale));
        break;
      default:
        break;
      }
      break;
    case at::ScalarType::BFloat16:
      switch (w.scalar_type()) {
      case at::ScalarType::Half:
        ok = launch_bgmv_kernel(static_cast<float *>(y.data_ptr()),
                                static_cast<nv_bfloat16 *>(x.data_ptr()),
                                static_cast<nv_half *>(w.data_ptr()),
                                indicies.data_ptr<int64_t>(), h_in, h_out, 0,
                                h_out, B, num_layers, layer_idx,
                                static_cast<float>(scale));
        break;
      case at::ScalarType::BFloat16:
        ok = launch_bgmv_kernel(static_cast<float *>(y.data_ptr()),
                                static_cast<nv_bfloat16 *>(x.data_ptr()),
                                static_cast<nv_bfloat16 *>(w.data_ptr()),
                                indicies.data_ptr<int64_t>(), h_in, h_out, 0,
                                h_out, B, num_layers, layer_idx,
                                static_cast<float>(scale));
        break;
      default:
        break;
      }
      break;
    default:
      break;
    }
  }
  TORCH_CHECK(ok, "No suitable kernel. h_in=", h_in, " h_out=", h_out,
              " dtype=", x.scalar_type(), " out_dtype=", y.scalar_type());
}

"""

CPP_SOURCE = r"""

#include <torch/extension.h>

void dispatch_bgmv(torch::Tensor y, torch::Tensor x, torch::Tensor w,
                   torch::Tensor indicies, int64_t layer_idx, double scale);

"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="bgmv_shrink_ext",
            cpp_sources=[CPP_SOURCE],
            cuda_sources=[CUDA_SOURCE],
            functions=["dispatch_bgmv"],
            extra_cuda_cflags=[
                "-O2",
                "--expt-relaxed-constexpr",
                # The kernel converts half/bfloat16 to float via `float(v)`, so
                # the implicit conversion operators must stay available.
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
            ],
            verbose=False,
        )
    return _MODULE


def optimized_impl(*, y, x, w_t_all, indicies, layer_idx, scale):
    # The kernel accumulates into Y in place; accumulate into a private copy so
    # the caller's buffer is not shared with another implementation.
    y = y.clone()
    _get_module().dispatch_bgmv(y, x, w_t_all, indicies, layer_idx, scale)
    return y
