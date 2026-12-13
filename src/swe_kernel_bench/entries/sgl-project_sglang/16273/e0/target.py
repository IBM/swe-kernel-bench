# Upstream legal notices.
# Copyright 2023-2024 SGLang Team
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

"""Warp-per-row CUDA scatter of K/V rows into the paged KV cache.

The kernel is specialized at compile time on the row size in bytes and on PDL support;
wide rows are split across 2 or 4 warps.
"""

import os
import tempfile
from typing import Tuple

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SOURCE = r"""
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace device {

inline constexpr auto kWarpThreads = 32u;

namespace details {

template <std::size_t N>
struct uint_trait {};
template <>
struct uint_trait<1> {
  using type = uint8_t;
};
template <>
struct uint_trait<2> {
  using type = uint16_t;
};
template <>
struct uint_trait<4> {
  using type = uint32_t;
};
template <>
struct uint_trait<8> {
  using type = uint64_t;
};

template <typename T>
using sized_int = typename uint_trait<sizeof(T)>::type;

}  // namespace details

template <typename T, std::size_t N>
struct alignas(sizeof(T) * N) aligned_storage {
  T data[N];
};

template <typename T, std::size_t N>
struct aligned_vector {
 private:
  /// NOTE: 1. must be pow of two 2. 16 * 8 = 128 byte, which is the max vector size supported by most devices
  static_assert((N > 0 && (N & (N - 1)) == 0) && sizeof(T) * N <= 16, "CUDA only support at most 128B vector op");
  using element_t = typename details::sized_int<T>;
  using storage_t = aligned_storage<element_t, N>;

 public:
  template <typename U>
  __forceinline__ __device__ void load(const U* ptr, std::size_t offset = 0) {
    static_assert(std::is_same_v<U, T> || std::is_same_v<U, void>);
    m_storage = reinterpret_cast<const storage_t*>(ptr)[offset];
  }
  template <typename U>
  __forceinline__ __device__ void store(U* ptr, std::size_t offset = 0) const {
    static_assert(std::is_same_v<U, T> || std::is_same_v<U, void>);
    reinterpret_cast<storage_t*>(ptr)[offset] = m_storage;
  }

 private:
  storage_t m_storage;
};

namespace pointer {

// we only allow void * pointer arithmetic for safety
template <typename T, typename... U>
__always_inline __device__ auto offset(T* ptr, U... offset) -> void* {
  static_assert(std::is_same_v<T, void>, "Pointer arithmetic is only allowed for void* pointers");
  return static_cast<char*>(ptr) + (... + offset);
}

template <typename T, typename... U>
__always_inline __device__ auto offset(const T* ptr, U... offset) -> const void* {
  static_assert(std::is_same_v<T, void>, "Pointer arithmetic is only allowed for void* pointers");
  return static_cast<const char*>(ptr) + (... + offset);
}

}  // namespace pointer

template <bool kUsePDL>
__forceinline__ __device__ void PDLWaitPrimary() {
  if constexpr (kUsePDL) {
    asm volatile("griddepcontrol.wait;");
  }
}

template <bool kUsePDL>
__forceinline__ __device__ void PDLTriggerSecondary() {
  if constexpr (kUsePDL) {
    asm volatile("griddepcontrol.launch_dependents;");
  }
}

namespace warp {

template <typename T, std::size_t kThreads = kWarpThreads>
__forceinline__ __device__ T load(const void* ptr) {
  return static_cast<const T*>(ptr)[threadIdx.x % kWarpThreads];
}

template <std::size_t kThreads = kWarpThreads, typename T>
__forceinline__ __device__ void store(void* ptr, T val) {
  static_cast<T*>(ptr)[threadIdx.x % kWarpThreads] = val;
}

}  // namespace warp
}  // namespace device

namespace {

struct StoreKVCacheParams {
  const void* __restrict__ k;
  const void* __restrict__ v;
  void* __restrict__ k_cache;
  void* __restrict__ v_cache;
  const void* __restrict__ indices;
  int64_t stride_k_bytes;
  int64_t stride_v_bytes;
  int64_t stride_cache_bytes;
  int64_t stride_indices;
  uint32_t batch_size;
};

constexpr uint32_t kNumWarps = 4;
constexpr uint32_t kThreadsPerBlock = kNumWarps * device::kWarpThreads;

template <int64_t kElementBytes>
__device__ void copy_impl(
    const void* __restrict__ k_src,
    const void* __restrict__ v_src,
    void* __restrict__ k_dst,
    void* __restrict__ v_dst) {
  using namespace device;
  constexpr int64_t kAlignment = (kElementBytes % (16 * kWarpThreads) == 0) ? 16
                                 : kElementBytes % (8 * kWarpThreads) == 0  ? 8
                                 : kElementBytes % (4 * kWarpThreads) == 0  ? 4
                                 : kElementBytes % 4 == 0                   ? 4
                                                                            : 0;

  static_assert(kAlignment > 0, "Element size must be multiple of 4 bytes");

  using vec_t = aligned_vector<uint32_t, kAlignment / 4>;
  constexpr auto kLoopBytes = sizeof(vec_t) * kWarpThreads;
  constexpr auto kLoopCount = kElementBytes / kLoopBytes;

#pragma unroll
  for (int64_t i = 0; i < kLoopCount; ++i) {
    const auto k = warp::load<vec_t>(pointer::offset(k_src, i * kLoopBytes));
    const auto v = warp::load<vec_t>(pointer::offset(v_src, i * kLoopBytes));
    warp::store(pointer::offset(k_dst, i * kLoopBytes), k);
    warp::store(pointer::offset(v_dst, i * kLoopBytes), v);
  }

  // handle the epilogue if any
  if constexpr (kLoopCount * kLoopBytes < kElementBytes) {
    constexpr auto kOffset = kLoopCount * kLoopBytes;
    if ((threadIdx.x % kWarpThreads) * sizeof(vec_t) < kElementBytes - kOffset) {
      const auto k = warp::load<vec_t>(pointer::offset(k_src, kOffset));
      const auto v = warp::load<vec_t>(pointer::offset(v_src, kOffset));
      warp::store(pointer::offset(k_dst, kOffset), k);
      warp::store(pointer::offset(v_dst, kOffset), v);
    }
  }
}

// Each warp handles one item
template <int64_t kElementBytes, int kSplit, bool kUsePDL, typename T>
__global__ void store_kvcache(const __grid_constant__ StoreKVCacheParams params) {
  using namespace device;
  constexpr auto kSplitSize = kElementBytes / kSplit;
  const uint32_t warp_id = blockIdx.x * kNumWarps + threadIdx.x / kWarpThreads;
  const uint32_t item_id = warp_id / kSplit;
  const uint32_t split_id = warp_id % kSplit;
  const auto& [
    k_input, v_input, k_cache, v_cache, indices, // ptr
    stride_k, stride_v, stride_cache, stride_indices, batch_size // size
  ] = params;
  if (item_id >= batch_size) return;

  const auto index_ptr = static_cast<const T*>(indices) + item_id * stride_indices;
  PDLWaitPrimary<kUsePDL>();

  const auto index = *index_ptr;
  const auto k_src = pointer::offset(k_input, item_id * stride_k, split_id * kSplitSize);
  const auto v_src = pointer::offset(v_input, item_id * stride_v, split_id * kSplitSize);
  const auto k_dst = pointer::offset(k_cache, index * stride_cache, split_id * kSplitSize);
  const auto v_dst = pointer::offset(v_cache, index * stride_cache, split_id * kSplitSize);

  copy_impl<kSplitSize>(k_src, v_src, k_dst, v_dst);
  PDLTriggerSecondary<kUsePDL>();
}

// Launch helper: mirrors the repo's LaunchKernel(...).enable_pdl(kUsePDL)(kernel, params)
template <typename Kernel>
void launch_kernel(
    Kernel kernel,
    const uint32_t num_blocks,
    const bool use_pdl,
    const StoreKVCacheParams& params,
    cudaStream_t stream) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(num_blocks);
  config.blockDim = dim3(kThreadsPerBlock);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  if (use_pdl) {
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.numAttrs = 1;
    config.attrs = attrs;
  } else {
    config.numAttrs = 0;
  }
  TORCH_CHECK(cudaLaunchKernelEx(&config, kernel, params) == cudaSuccess, cudaGetErrorString(cudaGetLastError()));
}

template <int64_t kElementBytes, bool kUsePDL>
struct StoreKVCacheKernel {
  static_assert(kElementBytes > 0 && kElementBytes % 4 == 0);

  template <int kSplit, typename T>
  static constexpr auto store_kernel = store_kvcache<kElementBytes, kSplit, kUsePDL, T>;

  template <typename T>
  static auto get_kernel(const int num_split) {
    // only apply split optimization when element size is aligned
    if constexpr (kElementBytes % (4 * 128) == 0) {
      if (num_split == 4) return store_kernel<4, T>;
    }
    if constexpr (kElementBytes % (2 * 128) == 0) {
      if (num_split == 2) return store_kernel<2, T>;
    }
    TORCH_CHECK(num_split == 1, "Unsupported num_split for this element size");
    return store_kernel<1, T>;
  }

  static void
  run(const at::Tensor& k,
      const at::Tensor& v,
      at::Tensor& k_cache,
      at::Tensor& v_cache,
      const at::Tensor& indices,
      const int num_split) {
    const int64_t dtype_size = k.element_size();
    const uint32_t num_elements = static_cast<uint32_t>(k.size(0));
    TORCH_CHECK(kElementBytes == dtype_size * k.size(1));

    const auto params = StoreKVCacheParams{
        .k = k.data_ptr(),
        .v = v.data_ptr(),
        .k_cache = k_cache.data_ptr(),
        .v_cache = v_cache.data_ptr(),
        .indices = indices.data_ptr(),
        .stride_k_bytes = k.stride(0) * dtype_size,
        .stride_v_bytes = v.stride(0) * dtype_size,
        .stride_cache_bytes = k_cache.stride(0) * dtype_size,
        .stride_indices = indices.stride(0),
        .batch_size = num_elements,
    };
    // select kernel and update num_split if needed
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const auto num_blocks = (num_elements * num_split + kNumWarps - 1) / kNumWarps;
    if (indices.scalar_type() == at::kInt) {
      launch_kernel(get_kernel<int32_t>(num_split), num_blocks, kUsePDL, params, stream);
    } else {
      launch_kernel(get_kernel<int64_t>(num_split), num_blocks, kUsePDL, params, stream);
    }
  }
};

}  // namespace

void store_cache(
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& k_cache,
    at::Tensor& v_cache,
    const at::Tensor& indices,
    const int64_t num_split) {
  StoreKVCacheKernel<ROW_BYTES, USE_PDL>::run(
      k, v, k_cache, v_cache, indices, static_cast<int>(num_split));
}
"""

_CPP_SOURCE = r"""
#include <torch/extension.h>

void store_cache(
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& k_cache,
    at::Tensor& v_cache,
    const at::Tensor& indices,
    const int64_t num_split);
"""

_MODULES = {}


def _is_arch_support_pdl() -> bool:
    return torch.cuda.get_device_capability(torch.cuda.current_device())[0] >= 9


def _get_module(row_bytes: int, use_pdl: bool):
    """Compile the kernel with kElementBytes (row_bytes) and kUsePDL as compile-time
    constants, mirroring `make_cpp_args(row_bytes, is_arch_support_pdl())` ->
    `StoreKVCacheKernel<row_bytes, use_pdl>`.
    """
    key = (row_bytes, use_pdl)
    mod = _MODULES.get(key)
    if mod is not None:
        return mod

    assert row_bytes % 4 == 0, f"row_bytes={row_bytes} must be a multiple of 4"

    name = f"jit_store_cache_{row_bytes}_{int(use_pdl)}"
    build_dir = os.path.join(tempfile.gettempdir(), name)
    os.makedirs(build_dir, exist_ok=True)

    mod = load_inline(
        name=name,
        cpp_sources=_CPP_SOURCE,
        cuda_sources=_CUDA_SOURCE,
        functions=["store_cache"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            f"-DROW_BYTES={row_bytes}",
            f"-DUSE_PDL={'true' if use_pdl else 'false'}",
        ],
        build_directory=build_dir,
        verbose=False,
    )
    _MODULES[key] = mod
    return mod


def optimized_impl(
    *,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    row_bytes = k.shape[-1] * k.element_size()
    module = _get_module(row_bytes, _is_arch_support_pdl())
    if row_bytes % 2048 == 0:
        num_split = 4
    elif row_bytes % 1024 == 0:
        num_split = 2
    else:
        num_split = 1
    module.store_cache(k, v, k_cache, v_cache, indices, num_split)
    return k_cache, v_cache
