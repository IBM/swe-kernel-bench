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
# Copyright (c) 2025 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
#
# End upstream legal notices.

"""BGMV MoE LoRA-B expand CUDA kernel (moe_bgmv_expand_sliced_kernel).

One block per (pair, feature tile, slice) with a (tx, ty, tz) thread block,
vectorized vec_t loads over the rank dimension, a cg::thread_block_tile<tx>
shfl_down reduction, and a single atomicAdd per output column that fuses the
MoE routing-weight scale with the cross-expert / cross-slice accumulation.
"""

import functools
from typing import List

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

namespace cg = cooperative_groups;

#define BGMV_INLINE inline __attribute__((always_inline)) __device__

// ------------------------------------------------------------
// Minimal vec_t: vec_size/8 packed int4 loads, element access by index.
// (mirrors flashinfer/vec_dtypes.cuh vec_t<half|nv_bfloat16, vec_size>)
// ------------------------------------------------------------
template <typename T, size_t vec_size>
struct vec_t {
  static_assert(vec_size % 8 == 0, "Invalid vector size");
  int4 data[vec_size / 8];
  BGMV_INLINE T& operator[](size_t i) { return ((T*)data)[i]; }
  BGMV_INLINE const T& operator[](size_t i) const { return ((const T*)data)[i]; }
  BGMV_INLINE void load(const T* ptr) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      data[i] = ((const int4*)ptr)[i];
    }
  }
};

// ------------------------------------------------------------
// Kernel tuning parameters (csrc/bgmv_moe/kernel_config.h)
// ------------------------------------------------------------
struct MoeExpandKernelConfig {
  static constexpr int tz = 4;
  static constexpr int vec_size = 8;
};

// ============================================================
// MoE BGMV Expand Sliced Kernel
// ============================================================
template <int feat_in, int feat_out, size_t vec_size, int tx, int ty, int tz, typename in_T,
          typename W_T>
__global__ void moe_bgmv_expand_sliced_kernel(
    float* __restrict__ Y, const in_T* __restrict__ X, W_T** __restrict__ w_ptr,
    const int64_t* __restrict__ sorted_token_ids, const int64_t* __restrict__ expert_ids,
    const int64_t* __restrict__ lora_indices, const float* __restrict__ topk_weights,
    const int64_t* __restrict__ slice_start_loc, int64_t num_pairs, int64_t num_experts,
    int64_t total_feat_out, int32_t current_feat_out, int64_t num_tokens, int64_t lora_stride,
    float scale) {
  size_t pair_idx = blockIdx.x;
  size_t tile_idx = blockIdx.y;
  int64_t token_idx = sorted_token_ids[pair_idx];
  if (token_idx < 0 || token_idx >= num_tokens) return;
  int64_t lora_id = lora_indices[token_idx];
  if (lora_id < 0) return;
  int slice_id = blockIdx.z;
  int64_t expert_id = expert_ids[pair_idx];
  float topk_w = topk_weights[pair_idx];
  int64_t col_offset = slice_start_loc[slice_id];
  const W_T* W = w_ptr[slice_id * num_experts + expert_id] + lora_id * lora_stride;
  auto block = cg::this_thread_block();
  vec_t<in_T, vec_size> x_vec;
  x_vec.load(X + slice_id * num_pairs * feat_in + pair_idx * feat_in + threadIdx.x * vec_size);
  vec_t<W_T, vec_size> w_vec;
  w_vec.load(W + (tile_idx * tz * ty) * feat_in + block.thread_rank() * vec_size);
  float sum = 0.f;
#pragma unroll
  for (size_t i = 0; i < vec_size; ++i) sum += float(w_vec[i]) * float(x_vec[i]) * scale;
  cg::thread_block_tile<tx> g = cg::tiled_partition<tx>(block);
#pragma unroll
  for (size_t offset = tx / 2; offset > 0; offset /= 2) sum += g.shfl_down(sum, offset);
  sum = g.shfl(sum, 0);
  if (threadIdx.x == 0) {
    int out_col = col_offset + tile_idx * (tz * ty) + threadIdx.z * ty + threadIdx.y;
    atomicAdd(Y + token_idx * total_feat_out + out_col, sum * topk_w);
  }
}

// ============================================================
// Host-side dispatch: Expand
// ============================================================
template <int feat_in, int feat_out, typename in_T, typename W_T>
void moe_bgmv_expand_sliced(float* __restrict__ Y, const in_T* __restrict__ X,
                            W_T** __restrict__ w_ptr, const int64_t* sorted_token_ids,
                            const int64_t* expert_ids, const int64_t* lora_indices,
                            const float* topk_weights, const int64_t* slice_start_loc,
                            int64_t num_pairs, int64_t num_slices, int64_t num_experts,
                            int64_t total_feat_out, int32_t current_feat_out, int64_t num_tokens,
                            int64_t lora_stride, float scale, cudaStream_t stream) {
  constexpr size_t vec_size = MoeExpandKernelConfig::vec_size;
  constexpr int tz = MoeExpandKernelConfig::tz;
  static_assert(feat_in % vec_size == 0);
  constexpr int tx = feat_in / vec_size;

  if constexpr (32 % tx == 0 && feat_out % (32 / tx * tz) == 0) {
    constexpr int ty = 32 / tx;
    moe_bgmv_expand_sliced_kernel<feat_in, feat_out, vec_size, tx, ty, tz, in_T, W_T>
        <<<dim3(num_pairs, feat_out / (ty * tz), num_slices), dim3(tx, ty, tz), 0, stream>>>(
            Y, X, w_ptr, sorted_token_ids, expert_ids, lora_indices, topk_weights, slice_start_loc,
            num_pairs, num_experts, total_feat_out, current_feat_out, num_tokens, lora_stride,
            scale);
  } else if constexpr (16 % tx == 0 && feat_out % (16 / tx * tz) == 0) {
    constexpr int ty = 16 / tx;
    moe_bgmv_expand_sliced_kernel<feat_in, feat_out, vec_size, tx, ty, tz, in_T, W_T>
        <<<dim3(num_pairs, feat_out / (ty * tz), num_slices), dim3(tx, ty, tz), 0, stream>>>(
            Y, X, w_ptr, sorted_token_ids, expert_ids, lora_indices, topk_weights, slice_start_loc,
            num_pairs, num_experts, total_feat_out, current_feat_out, num_tokens, lora_stride,
            scale);
  } else if constexpr (8 % tx == 0 && feat_out % (8 / tx * tz) == 0) {
    constexpr int ty = 8 / tx;
    moe_bgmv_expand_sliced_kernel<feat_in, feat_out, vec_size, tx, ty, tz, in_T, W_T>
        <<<dim3(num_pairs, feat_out / (ty * tz), num_slices), dim3(tx, ty, tz), 0, stream>>>(
            Y, X, w_ptr, sorted_token_ids, expert_ids, lora_indices, topk_weights, slice_start_loc,
            num_pairs, num_experts, total_feat_out, current_feat_out, num_tokens, lora_stride,
            scale);
  }
}

// ------------------------------------------------------------
// Dimension dispatch (csrc/bgmv_moe/moe_bgmv_ops.cu:
// launch_moe_expand_sliced_kernel / bgmv_moe_expand), restricted to the
// (narrow=rank, wide=hidden) pairs the benchmarked workloads use.
// ------------------------------------------------------------
inline constexpr uint64_t pack_u32(uint32_t a, uint32_t b) {
  return (uint64_t(a) << 32) | uint64_t(b);
}

#define FOR_MOE_WIDE(f, in_T, W_T, narrow) \
  f(in_T, W_T, narrow, 768)                \
  f(in_T, W_T, narrow, 2048)               \
  f(in_T, W_T, narrow, 2688)               \
  f(in_T, W_T, narrow, 3072)

#define FOR_MOE_WIDE_NARROW(f, in_T, W_T) \
  FOR_MOE_WIDE(f, in_T, W_T, 8)           \
  FOR_MOE_WIDE(f, in_T, W_T, 16)          \
  FOR_MOE_WIDE(f, in_T, W_T, 32)          \
  FOR_MOE_WIDE(f, in_T, W_T, 64)

template <typename T>
inline bool launch_moe_expand_sliced_kernel(
    float* Y, const T* X, T** w_ptr, const int64_t* sorted_token_ids, const int64_t* expert_ids,
    const int64_t* lora_indices, const float* topk_weights, const int64_t* slice_start_loc,
    uint32_t feat_in, uint32_t feat_out, int64_t num_pairs, int64_t num_slices,
    int64_t num_experts, int64_t total_feat_out, int64_t num_tokens, int64_t lora_stride,
    cudaStream_t stream) {
  switch (pack_u32(feat_in, feat_out)) {
#define CASE_MOE_EXPAND(in_T, W_T, narrow, wide)                                                \
  case pack_u32(narrow, wide):                                                                  \
    moe_bgmv_expand_sliced<narrow, wide, in_T, W_T>(                                            \
        Y, X, w_ptr, sorted_token_ids, expert_ids, lora_indices, topk_weights, slice_start_loc, \
        num_pairs, num_slices, num_experts, total_feat_out, wide, num_tokens, lora_stride, 1.0f, \
        stream);                                                                                \
    return true;
    FOR_MOE_WIDE_NARROW(CASE_MOE_EXPAND, T, T)
#undef CASE_MOE_EXPAND
    default:
      return false;
  }
}

// ------------------------------------------------------------
// Entry point
// ------------------------------------------------------------
void bgmv_moe_expand(at::Tensor y, at::Tensor x, at::Tensor w_ptr, at::Tensor sorted_token_ids,
                     at::Tensor expert_ids, at::Tensor topk_weights, at::Tensor lora_indices,
                     at::Tensor slice_start_loc, int64_t first_feat_out, int64_t lora_stride) {
  TORCH_CHECK(y.scalar_type() == at::kFloat, "y must be float32 accumulation buffer");
  TORCH_CHECK(first_feat_out > 0, "first_feat_out must be positive");

  int64_t num_slices = x.size(0);
  int64_t num_pairs = sorted_token_ids.size(0);
  int64_t num_tokens = lora_indices.size(0);
  int64_t feat_in = x.size(2);
  int64_t total_feat_out = y.size(1);
  int64_t num_experts = w_ptr.size(1);

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  bool ok = false;

  if (x.scalar_type() == at::kBFloat16) {
    ok = launch_moe_expand_sliced_kernel<nv_bfloat16>(
        static_cast<float*>(y.data_ptr()), static_cast<const nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<nv_bfloat16**>(static_cast<int64_t*>(w_ptr.data_ptr())),
        static_cast<const int64_t*>(sorted_token_ids.data_ptr()),
        static_cast<const int64_t*>(expert_ids.data_ptr()),
        static_cast<const int64_t*>(lora_indices.data_ptr()),
        static_cast<const float*>(topk_weights.data_ptr()),
        static_cast<const int64_t*>(slice_start_loc.data_ptr()), feat_in,
        static_cast<uint32_t>(first_feat_out), num_pairs, num_slices, num_experts, total_feat_out,
        num_tokens, lora_stride, stream);
  } else if (x.scalar_type() == at::kHalf) {
    ok = launch_moe_expand_sliced_kernel<half>(
        static_cast<float*>(y.data_ptr()), static_cast<const half*>(x.data_ptr()),
        reinterpret_cast<half**>(static_cast<int64_t*>(w_ptr.data_ptr())),
        static_cast<const int64_t*>(sorted_token_ids.data_ptr()),
        static_cast<const int64_t*>(expert_ids.data_ptr()),
        static_cast<const int64_t*>(lora_indices.data_ptr()),
        static_cast<const float*>(topk_weights.data_ptr()),
        static_cast<const int64_t*>(slice_start_loc.data_ptr()), feat_in,
        static_cast<uint32_t>(first_feat_out), num_pairs, num_slices, num_experts, total_feat_out,
        num_tokens, lora_stride, stream);
  } else {
    TORCH_CHECK(false, "unsupported dtype for bgmv_moe_expand");
  }

  TORCH_CHECK(ok, "BGMV MoE expand failed. feat_in=", feat_in, " feat_out=", first_feat_out,
              ". Dimension pair not compiled.");
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
#include <cstdint>

void bgmv_moe_expand(at::Tensor y, at::Tensor x, at::Tensor w_ptr, at::Tensor sorted_token_ids,
                     at::Tensor expert_ids, at::Tensor topk_weights, at::Tensor lora_indices,
                     at::Tensor slice_start_loc, int64_t first_feat_out, int64_t lora_stride);
"""


@functools.cache
def _mod():
    return load_inline(
        name="bgmv_moe_expand_ext",
        cpp_sources=_CPP_SRC,
        cuda_sources=_CUDA_SRC,
        functions=["bgmv_moe_expand"],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            # load_inline injects -D__CUDA_NO_{HALF,BFLOAT16}_CONVERSIONS__, which
            # the upstream flashinfer build does not define; the kernel relies on
            # the implicit half/bf16 -> float conversions.
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
        verbose=False,
    )


def optimized_impl(
    *,
    shrink_out: torch.Tensor,  # [num_slices, num_pairs, rank]
    lora_b_weights: List[torch.Tensor],  # each [max_loras, num_experts, feat_out, rank]
    sorted_token_ids: torch.Tensor,  # [num_pairs]
    expert_ids: torch.Tensor,  # [num_pairs]
    topk_weights: torch.Tensor,  # [num_pairs], float32
    lora_indices: torch.Tensor,  # [num_tokens]
    slice_start_loc: torch.Tensor,  # [num_slices], int64
    w_ptr: torch.Tensor,  # [num_slices, num_experts] int64 pointer table
    lora_stride: int,
    num_tokens: int,
) -> torch.Tensor:
    num_slices = len(lora_b_weights)
    feat_out_per_slice = [lora_b_weights[s].size(2) for s in range(num_slices)]
    total_feat_out = sum(feat_out_per_slice)
    device = shrink_out.device

    y = torch.zeros(num_tokens, total_feat_out, dtype=torch.float32, device=device)

    _mod().bgmv_moe_expand(
        y,
        shrink_out,
        w_ptr,
        sorted_token_ids,
        expert_ids,
        topk_weights,
        lora_indices,
        slice_start_loc,
        feat_out_per_slice[0],
        lora_stride,
    )
    return y
