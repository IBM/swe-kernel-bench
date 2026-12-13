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
# Copyright 2014 Maxim Milakov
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
# Upstream attribution: milakov/int_fastdiv.
#
# End upstream legal notices.

"""Append new keys/values to a paged KV cache (CUDA)."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SOURCE = r"""
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace flashinfer {

struct uint_fastdiv {
  uint32_t d;
  uint32_t m;
  uint32_t s;
  uint32_t a;

  __host__ uint_fastdiv(uint32_t d) : d(d) {
    unsigned int p, nc, delta, q1, r1, q2, r2;
    a = 0;
    nc = unsigned(-1) - unsigned(-d) % d;
    p = 31;
    q1 = 0x80000000 / nc;
    r1 = 0x80000000 - q1 * nc;
    q2 = 0x7FFFFFFF / d;
    r2 = 0x7FFFFFFF - q2 * d;
    do {
      p++;
      if (r1 >= nc - r1) {
        q1 = 2 * q1 + 1;
        r1 = 2 * r1 - nc;
      } else {
        q1 = 2 * q1;
        r1 = 2 * r1;
      }
      if (r2 + 1 >= d - r2) {
        if (q2 >= 0x7FFFFFFF) a = 1;
        q2 = 2 * q2 + 1;
        r2 = 2 * r2 + 1 - d;
      } else {
        if (q2 >= 0x80000000) a = 1;
        q2 = 2 * q2;
        r2 = 2 * r2 + 1;
      }
      delta = d - 1 - r2;
    } while (p < 64 && (q1 < delta || (q1 == delta && r1 == 0)));
    m = q2 + 1;
    s = p - 32;
  }

  __host__ __device__ __forceinline__ operator unsigned int() const { return d; }

  __host__ __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    if (d == 1) {
      q = n;
    } else {
#ifdef __CUDA_ARCH__
      q = __umulhi(m, n);
#else
      q = (((unsigned long long)((long long)m * (long long)n)) >> 32);
#endif
      q += a * n;
      q >>= s;
    }
    r = n - q * d;
  }
};

__host__ __device__ __forceinline__ uint32_t operator/(const uint32_t n,
                                                      const uint_fastdiv& divisor) {
  uint32_t q;
  if (divisor.d == 1) {
    q = n;
  } else {
#ifdef __CUDA_ARCH__
    q = __umulhi(divisor.m, n);
#else
    q = (((unsigned long long)((long long)divisor.m * (long long)n)) >> 32);
#endif
    q += divisor.a * n;
    q >>= divisor.s;
  }
  return q;
}

__host__ __device__ __forceinline__ uint32_t operator%(const uint32_t n,
                                                      const uint_fastdiv& divisor) {
  uint32_t quotient = n / divisor;
  uint32_t remainder = n - quotient * divisor;
  return remainder;
}

enum class QKVLayout { kNHD = 0U, kHND = 1U };

// vectorized copy helper: vec_size elements of DType, 16B chunks where possible
template <typename DType, uint32_t vec_size>
struct vec_t {
  __device__ __forceinline__ static void memcpy(DType* dst, const DType* src) {
    constexpr uint32_t bytes = vec_size * sizeof(DType);
    if constexpr (bytes % 16 == 0) {
#pragma unroll
      for (uint32_t i = 0; i < bytes / 16; ++i) {
        ((uint4*)dst)[i] = ((const uint4*)src)[i];
      }
    } else if constexpr (bytes % 8 == 0) {
#pragma unroll
      for (uint32_t i = 0; i < bytes / 8; ++i) {
        ((uint2*)dst)[i] = ((const uint2*)src)[i];
      }
    } else if constexpr (bytes % 4 == 0) {
#pragma unroll
      for (uint32_t i = 0; i < bytes / 4; ++i) {
        ((uint*)dst)[i] = ((const uint*)src)[i];
      }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < vec_size; ++i) {
        dst[i] = src[i];
      }
    }
  }
};

template <typename DType, typename IdType>
struct paged_kv_t {
  uint_fastdiv page_size;
  uint32_t num_heads;
  uint32_t head_dim;
  uint32_t batch_size;
  uint32_t stride_page;
  uint32_t stride_n;
  uint32_t stride_h;

  DType* k_data;
  DType* v_data;
  IdType* indices;

  IdType* indptr;
  IdType* last_page_len;
  IdType* rope_pos_offset;

  __host__ __forceinline__ paged_kv_t(uint32_t num_heads, uint32_t page_size, uint32_t head_dim,
                                      uint32_t batch_size, QKVLayout layout, DType* k_data,
                                      DType* v_data, const int64_t* kv_strides, IdType* indices,
                                      IdType* indptr, IdType* last_page_len,
                                      IdType* rope_pos_offset = nullptr)
      : page_size(page_size),
        num_heads(num_heads),
        head_dim(head_dim),
        batch_size(batch_size),
        indices(indices),
        indptr(indptr),
        last_page_len(last_page_len),
        rope_pos_offset(rope_pos_offset) {
    stride_page = kv_strides[0];
    this->k_data = k_data;
    this->v_data = v_data;
    stride_n = layout == QKVLayout::kHND ? kv_strides[2] : kv_strides[1];
    stride_h = layout == QKVLayout::kHND ? kv_strides[1] : kv_strides[2];
  }

  __host__ __device__ __forceinline__ size_t get_elem_offset(size_t page_idx, size_t head_idx,
                                                             size_t entry_idx,
                                                             size_t feat_idx) const {
    return page_idx * stride_page + head_idx * stride_h + entry_idx * stride_n + feat_idx;
  }

  __device__ __forceinline__ DType* get_k_ptr(IdType page_iter, uint32_t head_idx,
                                              uint32_t entry_idx, uint32_t feat_idx) const {
    return k_data + get_elem_offset(__ldg(indices + page_iter), head_idx, entry_idx, feat_idx);
  }

  __device__ __forceinline__ DType* get_v_ptr(IdType page_iter, uint32_t head_idx,
                                              uint32_t entry_idx, uint32_t feat_idx) const {
    return v_data + get_elem_offset(__ldg(indices + page_iter), head_idx, entry_idx, feat_idx);
  }
};

/*!
 * \brief CUDA kernel to append new keys/values to the paged key-value cache in the prefill phase
 */
template <uint32_t head_dim, uint32_t vec_size, typename DType, typename IdType>
__global__ void AppendPagedKVCachePrefillKernel(paged_kv_t<DType, IdType> paged_kv,
                                                DType* __restrict__ key, DType* __restrict__ value,
                                                IdType* __restrict__ append_indptr) {
  uint32_t tx = threadIdx.x, ty = threadIdx.y;
  uint32_t num_heads = paged_kv.num_heads;
  uint32_t batch_idx = blockIdx.x;
  uint32_t head_idx = ty;

  uint32_t seq_len =
      (paged_kv.indptr[batch_idx + 1] - paged_kv.indptr[batch_idx] - 1) * paged_kv.page_size +
      paged_kv.last_page_len[batch_idx];
  uint32_t append_seq_len = append_indptr[batch_idx + 1] - append_indptr[batch_idx];
  uint32_t append_start = seq_len - append_seq_len;

#pragma unroll 2
  for (uint32_t j = 0; j < append_seq_len; ++j) {
    uint32_t page_seq_idx = j + append_start;
    uint32_t page_iter = paged_kv.indptr[batch_idx] + page_seq_idx / paged_kv.page_size;
    uint32_t entry_idx = page_seq_idx % paged_kv.page_size;

    DType* k_ptr = paged_kv.get_k_ptr(page_iter, head_idx, entry_idx, tx * vec_size);
    DType* v_ptr = paged_kv.get_v_ptr(page_iter, head_idx, entry_idx, tx * vec_size);
    vec_t<DType, vec_size>::memcpy(
        k_ptr,
        key + ((append_indptr[batch_idx] + j) * num_heads + head_idx) * head_dim + tx * vec_size);

    vec_t<DType, vec_size>::memcpy(
        v_ptr,
        value + ((append_indptr[batch_idx] + j) * num_heads + head_idx) * head_dim + tx * vec_size);
  }
}

#define DISPATCH_HEAD_DIM(head_dim, HEAD_DIM, ...)  \
  switch (head_dim) {                               \
    case 64: {                                      \
      constexpr size_t HEAD_DIM = 64;               \
      __VA_ARGS__                                   \
      break;                                        \
    }                                               \
    case 128: {                                     \
      constexpr size_t HEAD_DIM = 128;              \
      __VA_ARGS__                                   \
      break;                                        \
    }                                               \
    case 256: {                                     \
      constexpr size_t HEAD_DIM = 256;              \
      __VA_ARGS__                                   \
      break;                                        \
    }                                               \
    default: {                                      \
      TORCH_CHECK(false, "unsupported head_dim");   \
    }                                               \
  }

template <typename DType, typename IdType>
cudaError_t AppendPagedKVCache(paged_kv_t<DType, IdType> paged_kv, DType* key, DType* value,
                               IdType* append_indptr, cudaStream_t stream = nullptr) {
  uint32_t head_dim = paged_kv.head_dim;
  uint32_t batch_size = paged_kv.batch_size;
  uint32_t num_heads = paged_kv.num_heads;
  DISPATCH_HEAD_DIM(head_dim, HEAD_DIM, {
    constexpr uint32_t vec_size = std::max(16 / sizeof(DType), HEAD_DIM / 32);
    uint32_t bdx = HEAD_DIM / vec_size;
    uint32_t bdy = num_heads;
    // NOTE(Zihao): could be slow for small batch size, will optimize later
    dim3 nblks(batch_size);
    dim3 nthrs(bdx, bdy);
    auto kernel = AppendPagedKVCachePrefillKernel<HEAD_DIM, vec_size, DType, IdType>;
    void* args[] = {(void*)&paged_kv, (void*)&key, (void*)&value, (void*)&append_indptr};
    cudaError_t err = cudaLaunchKernel((void*)kernel, nblks, nthrs, args, 0, stream);
    if (err != cudaSuccess) return err;
  });
  return cudaSuccess;
}

}  // namespace flashinfer

using namespace flashinfer;

void append_paged_kv_cache(torch::Tensor append_key, torch::Tensor append_value,
                           torch::Tensor append_indptr, torch::Tensor paged_k_cache,
                           torch::Tensor paged_v_cache, torch::Tensor kv_indices,
                           torch::Tensor kv_indptr, torch::Tensor kv_last_page_len,
                           unsigned int layout) {
  unsigned int batch_size = kv_last_page_len.size(0);
  QKVLayout kv_layout = QKVLayout(layout);

  unsigned int num_heads, page_size, head_dim;
  head_dim = paged_k_cache.size(3);
  if (kv_layout == QKVLayout::kHND) {
    num_heads = paged_k_cache.size(1);
    page_size = paged_k_cache.size(2);
  } else {
    page_size = paged_k_cache.size(1);
    num_heads = paged_k_cache.size(2);
  }

  auto k_strides = paged_k_cache.strides();
  auto v_strides = paged_v_cache.strides();
  TORCH_CHECK(k_strides == v_strides, "k/v strides must be identical");
  const int64_t* kv_cache_strides = k_strides.data();

  auto device = append_key.device();
  cudaStream_t torch_current_stream = c10::cuda::getCurrentCUDAStream(device.index());

  paged_kv_t<half, int32_t> paged_kv(
      num_heads, page_size, head_dim, batch_size, kv_layout,
      static_cast<half*>(paged_k_cache.data_ptr()), static_cast<half*>(paged_v_cache.data_ptr()),
      kv_cache_strides, static_cast<int32_t*>(kv_indices.data_ptr()),
      static_cast<int32_t*>(kv_indptr.data_ptr()),
      static_cast<int32_t*>(kv_last_page_len.data_ptr()));
  cudaError_t status =
      AppendPagedKVCache(paged_kv, static_cast<half*>(append_key.data_ptr()),
                         static_cast<half*>(append_value.data_ptr()),
                         static_cast<int32_t*>(append_indptr.data_ptr()), torch_current_stream);
  TORCH_CHECK(status == cudaSuccess,
              "AppendPagedKVCache failed with error: ", cudaGetErrorString(status));
}
"""

_CPP_SOURCE = r"""
void append_paged_kv_cache(torch::Tensor append_key, torch::Tensor append_value,
                           torch::Tensor append_indptr, torch::Tensor paged_k_cache,
                           torch::Tensor paged_v_cache, torch::Tensor kv_indices,
                           torch::Tensor kv_indptr, torch::Tensor kv_last_page_len,
                           unsigned int layout);
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = load_inline(
            name="append_paged_kv_cache_source",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["append_paged_kv_cache"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _module


def source_impl(
    *,
    append_key,
    append_value,
    append_indptr,
    batch_indices,
    positions,
    paged_k_cache,
    paged_v_cache,
    kv_indices,
    kv_indptr,
    kv_last_page_len,
):
    mod = _get_module()
    mod.append_paged_kv_cache(
        append_key,
        append_value,
        append_indptr,
        paged_k_cache,
        paged_v_cache,
        kv_indices,
        kv_indptr,
        kv_last_page_len,
        0,  # NHD
    )
    return paged_k_cache, paged_v_cache
