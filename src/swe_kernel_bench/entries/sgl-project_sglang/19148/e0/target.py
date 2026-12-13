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

"""Fused FP8 quantize-and-store of indexer keys into the paged index-K cache.

One warp per token: warp absmax reduction, FP32 scale, FP8 E4M3 quantize/pack,
and a single-pass write of the 128 key bytes plus the 4-byte scale into the
paged uint8 buffer.
"""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

constexpr float kFP8E4M3Max = 448.0f;

struct FusedStoreCacheParam {
  const void* __restrict__ input;
  void* __restrict__ cache;
  const void* __restrict__ indices;
  uint32_t num_tokens;
};

__device__ __forceinline__ float fp8_e4m3_clip(float val) {
  return fmaxf(fminf(val, kFP8E4M3Max), -kFP8E4M3Max);
}

__device__ __forceinline__ __nv_fp8x2_storage_t pack_fp8(float x, float y) {
  float2 v = make_float2(fp8_e4m3_clip(x), fp8_e4m3_clip(y));
  return __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

// 8 bytes of packed bf16 (4 elements) per lane
struct alignas(8) InStorage {
  __nv_bfloat162 x[2];
};

// 4 bytes of packed fp8 (4 elements) per lane
struct alignas(4) OutStorage {
  __nv_fp8x2_storage_t x[2];
};

template <typename IndicesT, uint32_t kPageBits>
__global__ void fused_store_indexer_cache(const __grid_constant__ FusedStoreCacheParam param) {
  /// NOTE: 132 = 128 + 4
  constexpr int64_t kPageBytes = 132 << kPageBits;

  // each warp handles 128 elements, each block handles multiple rows
  const void* __restrict__ input = param.input;
  void* __restrict__ cache = param.cache;
  const void* __restrict__ indices = param.indices;
  const uint32_t num_tokens = param.num_tokens;

  const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  const auto global_wid = global_tid / 32;
  const auto lane_id = threadIdx.x % 32;

  if (global_wid >= num_tokens) return;

  // prefetch the index
  const auto index = static_cast<const IndicesT*>(indices)[global_wid];
  // always load the value from input (don't store if invalid)
  const InStorage elems = static_cast<const InStorage*>(input)[global_tid];
  const float2 a = __bfloat1622float2(elems.x[0]);
  const float2 b = __bfloat1622float2(elems.x[1]);
  const float x0 = a.x, x1 = a.y, y0 = b.x, y1 = b.y;
  const auto local_max = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(y0), fabsf(y1)));
  const auto abs_max = warp_reduce_max(local_max);
  // use normal fp32 scale
  const auto scale = fmaxf(1e-4f, abs_max) / kFP8E4M3Max;
  const auto inv_scale = 1.0f / scale;
  const int32_t page = static_cast<int32_t>(index >> kPageBits);
  const int32_t offset = static_cast<int32_t>(index & ((1 << kPageBits) - 1));
  char* page_ptr = static_cast<char*>(cache) + static_cast<int64_t>(page) * kPageBytes;
  char* value_ptr = page_ptr + static_cast<int64_t>(offset) * 128;
  char* scale_ptr = page_ptr + (128 << kPageBits) + static_cast<int64_t>(offset) * 4;
  OutStorage result;
  result.x[0] = pack_fp8(x0 * inv_scale, x1 * inv_scale);
  result.x[1] = pack_fp8(y0 * inv_scale, y1 * inv_scale);
  reinterpret_cast<OutStorage*>(value_ptr)[lane_id] = result;
  reinterpret_cast<float*>(scale_ptr)[0] = scale;
}

}  // namespace

void fused_store_index_k_cache(at::Tensor input, at::Tensor cache, at::Tensor indices, int64_t page_size) {
  TORCH_CHECK(input.is_cuda() && cache.is_cuda() && indices.is_cuda());
  TORCH_CHECK(input.dim() == 2 && input.size(1) == 128);
  TORCH_CHECK(input.scalar_type() == at::kBFloat16);
  TORCH_CHECK(cache.scalar_type() == at::kByte);
  TORCH_CHECK(indices.scalar_type() == at::kLong);
  TORCH_CHECK(input.is_contiguous() && cache.is_contiguous() && indices.is_contiguous());

  const auto num_tokens = static_cast<uint32_t>(input.size(0));
  const FusedStoreCacheParam params{
      input.data_ptr(),
      cache.data_ptr(),
      indices.data_ptr(),
      num_tokens,
  };
  const int kBlockSize = 128;
  const int num_blocks = static_cast<int>((static_cast<int64_t>(num_tokens) * 32 + kBlockSize - 1) / kBlockSize);
  if (num_blocks == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream();
  switch (page_size) {
    case 64:
      fused_store_indexer_cache<int64_t, 6><<<num_blocks, kBlockSize, 0, stream>>>(params);
      break;
    case 1:
      fused_store_indexer_cache<int64_t, 0><<<num_blocks, kBlockSize, 0, stream>>>(params);
      break;
    default:
      TORCH_CHECK(false, "unsupported page_size");
  }
}
"""

_CPP_SRC = r"""
void fused_store_index_k_cache(at::Tensor input, at::Tensor cache, at::Tensor indices, int64_t page_size);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="nsa_fused_store_index_cache",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["fused_store_index_k_cache"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _MODULE


def optimized_impl(
    *,
    key: torch.Tensor,
    index_k_with_scale: torch.Tensor,
    out_cache_loc: torch.Tensor,
    page_size: int,
):
    """Quantize (num_tokens, 128) bf16 keys to FP8 and store them, with their
    FP32 scales, into the paged index-K-with-scale buffer.

    Returns views of the buffer: the FP8 key region and the FP32 scale region.
    """
    module = _get_module()

    head_dim = key.shape[-1]
    buf = index_k_with_scale

    if key.dim() != 2:
        key = key.view(-1, key.shape[-1])
    if not key.is_contiguous():
        key = key.contiguous()
    if not out_cache_loc.is_contiguous():
        out_cache_loc = out_cache_loc.contiguous()

    module.fused_store_index_k_cache(key, buf, out_cache_loc, page_size)

    k_region = buf[:, : page_size * head_dim].view(torch.float8_e4m3fn)
    s_region = buf[:, page_size * head_dim :].view(torch.float32)
    return k_region, s_region
