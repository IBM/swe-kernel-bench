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

import os

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

#define FI_CUDA_CALL(func)                       \
  {                                              \
    cudaError_t e = (func);                      \
    if (e != cudaSuccess) {                      \
      return e;                                  \
    }                                            \
  }

template <typename T>
__host__ __device__ __forceinline__ T ceil_div(const T x, const T y) {
  return (x + y - 1) / y;
}

struct uint_fastdiv {
  uint32_t d;
  uint32_t m;
  uint32_t s;
  uint32_t a;

  __host__ __device__ uint_fastdiv() : d(0), m(0), s(0), a(0) {}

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

// vec_t<DType, 2>::memcpy specializations (16-bit element types -> 32-bit copy)
template <typename DType>
struct vec2_copy;

template <>
struct vec2_copy<half> {
  __device__ __forceinline__ static void memcpy(half* dst, const half* src) {
    *((half2*)dst) = *((half2*)src);
  }
};

template <>
struct vec2_copy<nv_bfloat16> {
  __device__ __forceinline__ static void memcpy(nv_bfloat16* dst, const nv_bfloat16* src) {
    *((__nv_bfloat162*)dst) = *((__nv_bfloat162*)src);
  }
};

template <typename DType, typename IdType>
struct paged_kv_mla_t {
  uint32_t page_size;  // set as uint_fastdiv below
  uint_fastdiv page_size_fd;
  uint32_t head_dim_ckv;
  uint32_t head_dim_kpe;
  uint32_t batch_size;

  DType* ckv_data;
  DType* kpe_data;
  IdType* indices;
  IdType* indptr;
  IdType* last_page_len;

  size_t stride_page_ckv;
  size_t stride_n_ckv;
  size_t stride_page_kpe;
  size_t stride_n_kpe;

  __host__ __device__ __forceinline__ size_t get_elem_offset_ckv(size_t page_idx, size_t entry_idx,
                                                                 size_t feat_idx) const {
    return page_idx * stride_page_ckv + entry_idx * stride_n_ckv + feat_idx;
  }

  __host__ __device__ __forceinline__ size_t get_elem_offset_kpe(size_t page_idx, size_t entry_idx,
                                                                 size_t feat_idx) const {
    return page_idx * stride_page_kpe + entry_idx * stride_n_kpe + feat_idx;
  }

  __device__ __forceinline__ DType* get_ckv_ptr(size_t page_idx, size_t entry_idx,
                                                size_t feat_idx) const {
    return ckv_data + get_elem_offset_ckv(__ldg(indices + page_idx), entry_idx, feat_idx);
  }

  __device__ __forceinline__ DType* get_kpe_ptr(size_t page_idx, size_t entry_idx,
                                                size_t feat_idx) const {
    return kpe_data + get_elem_offset_kpe(__ldg(indices + page_idx), entry_idx, feat_idx);
  }
};

template <uint32_t head_dim_ckv, uint32_t head_dim_kpe, uint32_t vec_size, typename DType,
          typename IdType>
__global__ void AppendPagedKVMlaCacheKernel(paged_kv_mla_t<DType, IdType> paged_kv_mla,
                                            DType* __restrict__ append_ckv,
                                            DType* __restrict__ append_kpe,
                                            IdType* __restrict__ batch_indices,
                                            IdType* __restrict__ positions, uint32_t nnz,
                                            size_t append_ckv_stride_n,
                                            size_t append_kpe_stride_n) {
  uint32_t tx = threadIdx.x;
  uint32_t cta_id = blockIdx.x;
  uint32_t num_ctas = gridDim.x;

#pragma unroll 4
  for (uint32_t i = cta_id; i < nnz; i += num_ctas) {
    uint32_t page_iter, entry_idx;
    paged_kv_mla.page_size_fd.divmod(
        paged_kv_mla.indptr[batch_indices[i]] * paged_kv_mla.page_size + positions[i], page_iter,
        entry_idx);
    DType* ckv_ptr = paged_kv_mla.get_ckv_ptr(page_iter, entry_idx, tx * vec_size);
    vec2_copy<DType>::memcpy(ckv_ptr, append_ckv + i * append_ckv_stride_n + tx * vec_size);

    if (tx * vec_size < head_dim_kpe) {
      DType* kpe_ptr = paged_kv_mla.get_kpe_ptr(page_iter, entry_idx, tx * vec_size);
      vec2_copy<DType>::memcpy(kpe_ptr, append_kpe + i * append_kpe_stride_n + tx * vec_size);
    }
  }
}

template <typename DType, typename IdType>
cudaError_t AppendPagedKVMlaCache(paged_kv_mla_t<DType, IdType> paged_kv, DType* append_ckv,
                                  DType* append_kpe, IdType* batch_indices, IdType* positions,
                                  uint32_t nnz, size_t append_ckv_stride_n,
                                  size_t append_kpe_stride_n, cudaStream_t stream = nullptr) {
  int dev_id = 0;
  int num_sms = 0;
  int num_blocks_per_sm = 0;
  FI_CUDA_CALL(cudaGetDevice(&dev_id));
  FI_CUDA_CALL(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev_id));

  uint32_t head_dim_ckv = paged_kv.head_dim_ckv;
  uint32_t head_dim_kpe = paged_kv.head_dim_kpe;
  constexpr uint32_t HEAD_CKV_DIM = 512;
  constexpr uint32_t HEAD_KPE_DIM = 64;
  TORCH_CHECK(head_dim_ckv == HEAD_CKV_DIM, "head_dim_ckv must be equal to 512");
  TORCH_CHECK(head_dim_kpe == HEAD_KPE_DIM, "head_dim_kpe must be equal to 64");
  constexpr uint32_t vec_size = 2;

  uint32_t bdx = HEAD_CKV_DIM / vec_size;
  uint32_t num_threads = bdx;
  uint32_t smem_size = 0;
  auto kernel = AppendPagedKVMlaCacheKernel<HEAD_CKV_DIM, HEAD_KPE_DIM, vec_size, DType, IdType>;
  FI_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&num_blocks_per_sm, kernel,
                                                             num_threads, smem_size));
  num_blocks_per_sm = min(num_blocks_per_sm, ceil_div(int(nnz), num_sms));
  dim3 nblks(num_blocks_per_sm * num_sms);
  dim3 nthrs(bdx);
  void* args[] = {(void*)&paged_kv,
                  (void*)&append_ckv,
                  (void*)&append_kpe,
                  (void*)&batch_indices,
                  (void*)&positions,
                  (void*)&nnz,
                  (void*)&append_ckv_stride_n,
                  (void*)&append_kpe_stride_n};
  FI_CUDA_CALL(cudaLaunchKernel((void*)kernel, nblks, nthrs, args, 0, stream));
  return cudaSuccess;
}

void append_paged_mla_kv_cache(at::Tensor append_ckv, at::Tensor append_kpe,
                               at::Tensor batch_indices, at::Tensor positions,
                               at::Tensor ckv_cache, at::Tensor kpe_cache, at::Tensor kv_indices,
                               at::Tensor kv_indptr, at::Tensor kv_last_page_len) {
  unsigned int nnz = append_ckv.size(0);
  unsigned int batch_size = kv_last_page_len.size(0);
  unsigned int page_size = ckv_cache.size(1);
  unsigned int ckv_dim = ckv_cache.size(2);
  unsigned int kpe_dim = kpe_cache.size(2);

  const int64_t* ckv_strides = ckv_cache.strides().data();
  const int64_t* kpe_strides = kpe_cache.strides().data();
  auto append_ckv_stride_n = append_ckv.strides()[0];
  auto append_kpe_stride_n = append_kpe.strides()[0];

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto kv_scalar_dtype = ckv_cache.scalar_type();

  if (kv_scalar_dtype == at::ScalarType::Half) {
    using c_type = half;
    paged_kv_mla_t<c_type, int32_t> paged_mla_kv;
    paged_mla_kv.page_size = page_size;
    paged_mla_kv.page_size_fd = uint_fastdiv(page_size);
    paged_mla_kv.head_dim_ckv = ckv_dim;
    paged_mla_kv.head_dim_kpe = kpe_dim;
    paged_mla_kv.batch_size = batch_size;
    paged_mla_kv.ckv_data = static_cast<c_type*>(ckv_cache.data_ptr());
    paged_mla_kv.kpe_data = static_cast<c_type*>(kpe_cache.data_ptr());
    paged_mla_kv.indices = static_cast<int32_t*>(kv_indices.data_ptr());
    paged_mla_kv.indptr = static_cast<int32_t*>(kv_indptr.data_ptr());
    paged_mla_kv.last_page_len = static_cast<int32_t*>(kv_last_page_len.data_ptr());
    paged_mla_kv.stride_page_ckv = ckv_strides[0];
    paged_mla_kv.stride_n_ckv = ckv_strides[1];
    paged_mla_kv.stride_page_kpe = kpe_strides[0];
    paged_mla_kv.stride_n_kpe = kpe_strides[1];
    cudaError_t status = AppendPagedKVMlaCache(
        paged_mla_kv, static_cast<c_type*>(append_ckv.data_ptr()),
        static_cast<c_type*>(append_kpe.data_ptr()),
        static_cast<int32_t*>(batch_indices.data_ptr()),
        static_cast<int32_t*>(positions.data_ptr()), nnz, append_ckv_stride_n,
        append_kpe_stride_n, stream);
    TORCH_CHECK(status == cudaSuccess,
                "AppendPagedKVMlaCache failed with error: ", cudaGetErrorString(status));
  } else if (kv_scalar_dtype == at::ScalarType::BFloat16) {
    using c_type = nv_bfloat16;
    paged_kv_mla_t<c_type, int32_t> paged_mla_kv;
    paged_mla_kv.page_size = page_size;
    paged_mla_kv.page_size_fd = uint_fastdiv(page_size);
    paged_mla_kv.head_dim_ckv = ckv_dim;
    paged_mla_kv.head_dim_kpe = kpe_dim;
    paged_mla_kv.batch_size = batch_size;
    paged_mla_kv.ckv_data = static_cast<c_type*>(ckv_cache.data_ptr());
    paged_mla_kv.kpe_data = static_cast<c_type*>(kpe_cache.data_ptr());
    paged_mla_kv.indices = static_cast<int32_t*>(kv_indices.data_ptr());
    paged_mla_kv.indptr = static_cast<int32_t*>(kv_indptr.data_ptr());
    paged_mla_kv.last_page_len = static_cast<int32_t*>(kv_last_page_len.data_ptr());
    paged_mla_kv.stride_page_ckv = ckv_strides[0];
    paged_mla_kv.stride_n_ckv = ckv_strides[1];
    paged_mla_kv.stride_page_kpe = kpe_strides[0];
    paged_mla_kv.stride_n_kpe = kpe_strides[1];
    cudaError_t status = AppendPagedKVMlaCache(
        paged_mla_kv, static_cast<c_type*>(append_ckv.data_ptr()),
        static_cast<c_type*>(append_kpe.data_ptr()),
        static_cast<int32_t*>(batch_indices.data_ptr()),
        static_cast<int32_t*>(positions.data_ptr()), nnz, append_ckv_stride_n,
        append_kpe_stride_n, stream);
    TORCH_CHECK(status == cudaSuccess,
                "AppendPagedKVMlaCache failed with error: ", cudaGetErrorString(status));
  } else {
    TORCH_CHECK(false, "AppendPagedKVMlaCache: unsupported dtype");
  }
}
"""

_CPP_SRC = r"""
void append_paged_mla_kv_cache(at::Tensor append_ckv, at::Tensor append_kpe,
                               at::Tensor batch_indices, at::Tensor positions,
                               at::Tensor ckv_cache, at::Tensor kpe_cache, at::Tensor kv_indices,
                               at::Tensor kv_indptr, at::Tensor kv_last_page_len);
"""

_MOD = None


def _get_module():
    global _MOD
    if _MOD is None:
        _MOD = load_inline(
            name="append_paged_mla_kv_cache_ext",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["append_paged_mla_kv_cache"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
            build_directory=_build_dir(),
        )
    return _MOD


def _build_dir():
    d = os.path.join(
        os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_mla_page"),
        "append_paged_mla_kv_cache_ext",
    )
    os.makedirs(d, exist_ok=True)
    return d


def optimized_impl(
    *,
    append_ckv: torch.Tensor,
    append_kpe: torch.Tensor,
    batch_indices: torch.Tensor,
    positions: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_last_page_len: torch.Tensor,
):
    mod = _get_module()
    mod.append_paged_mla_kv_cache(
        append_ckv,
        append_kpe,
        batch_indices,
        positions,
        ckv_cache,
        kpe_cache,
        kv_indices,
        kv_indptr,
        kv_last_page_len,
    )
    return ckv_cache, kpe_cache
