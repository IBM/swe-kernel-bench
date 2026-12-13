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

"""LoRA-A shrink projection for MoE routing (fused CUDA kernel).

Multi-LoRA MoE BGMV shrink kernel:
  y[slice, pair, rank] += x[token] @ lora_a[lora_id, expert].T

Compute-bound; uses an async cp.async pipeline, RANK_TILE tiling for X reuse
and multi-pair blocking.
"""

import functools
from typing import List

import torch
from torch.utils.cpp_extension import load_inline

# ============================================================
# Minimal vectorized load type (vec_t) — int4-strided vector loads for
# 16/32-bit element types, providing the load()/operator[] surface the kernel
# uses.
# ============================================================
_VEC_DTYPES = r"""
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <type_traits>

namespace flashinfer {

#define FLASHINFER_INLINE inline __attribute__((always_inline)) __device__

// Explicit narrow<->float conversions. torch's load_inline defines
// __CUDA_NO_HALF_CONVERSIONS__ / __CUDA_NO_BFLOAT16_CONVERSIONS__, which hides
// the implicit operator float on __half / __nv_bfloat16, so the kernel converts
// through these helpers instead.
FLASHINFER_INLINE float to_float(const __half x) { return __half2float(x); }
FLASHINFER_INLINE float to_float(const __nv_bfloat16 x) { return __bfloat162float(x); }
FLASHINFER_INLINE float to_float(const float x) { return x; }

template <typename T>
FLASHINFER_INLINE T from_float(float x);
template <>
FLASHINFER_INLINE __half from_float<__half>(float x) {
  return __float2half(x);
}
template <>
FLASHINFER_INLINE __nv_bfloat16 from_float<__nv_bfloat16>(float x) {
  return __float2bfloat16(x);
}
template <>
FLASHINFER_INLINE float from_float<float>(float x) {
  return x;
}

// vec_size elements of T, loaded/stored through the widest aligned vector
// access that fits (int4 for >= 8 half-precision elements, else int/int2).
template <typename float_t, size_t vec_size>
struct vec_t {
  static constexpr size_t bytes = vec_size * sizeof(float_t);
  static_assert(bytes % 4 == 0 || bytes == 2, "unsupported vec_t width");

  float_t data[vec_size];

  FLASHINFER_INLINE float_t& operator[](size_t i) { return data[i]; }
  FLASHINFER_INLINE const float_t& operator[](size_t i) const { return data[i]; }
  FLASHINFER_INLINE float_t* ptr() { return data; }

  FLASHINFER_INLINE void load(const float_t* p) {
    if constexpr (bytes % 16 == 0) {
#pragma unroll
      for (size_t i = 0; i < bytes / 16; ++i) ((int4*)data)[i] = ((const int4*)p)[i];
    } else if constexpr (bytes % 8 == 0) {
#pragma unroll
      for (size_t i = 0; i < bytes / 8; ++i) ((int2*)data)[i] = ((const int2*)p)[i];
    } else if constexpr (bytes % 4 == 0) {
#pragma unroll
      for (size_t i = 0; i < bytes / 4; ++i) ((int*)data)[i] = ((const int*)p)[i];
    } else {
#pragma unroll
      for (size_t i = 0; i < vec_size; ++i) data[i] = p[i];
    }
  }

  FLASHINFER_INLINE void store(float_t* p) const {
    if constexpr (bytes % 16 == 0) {
#pragma unroll
      for (size_t i = 0; i < bytes / 16; ++i) ((int4*)p)[i] = ((const int4*)data)[i];
    } else if constexpr (bytes % 8 == 0) {
#pragma unroll
      for (size_t i = 0; i < bytes / 8; ++i) ((int2*)p)[i] = ((const int2*)data)[i];
    } else if constexpr (bytes % 4 == 0) {
#pragma unroll
      for (size_t i = 0; i < bytes / 4; ++i) ((int*)p)[i] = ((const int*)data)[i];
    } else {
#pragma unroll
      for (size_t i = 0; i < vec_size; ++i) p[i] = data[i];
    }
  }
};

}  // namespace flashinfer
"""

# ============================================================
# BGMV MoE kernel tuning parameters.
#
# Target: H100/H200 (sm_90, 228 KB shared memory per SM). The PR compiles this
# module for SM90+ only and validates it on SM {90, 100, 103}; below sm_90 the
# launcher falls back to PPB=1 with a 2-stage pipeline.
# ============================================================
_KERNEL_CONFIG = r"""
#pragma once

struct MoeShrinkKernelConfig {
  static constexpr int tx = 32;        // threads per warp (x-dimension)
  static constexpr int ty = 4;         // number of warps (y-dimension)
  static constexpr int vec_size = 8;   // elements per vectorized load
  static constexpr int rank_tile = 8;  // rank elements per block (8x X reuse)

  // Multi-pair decode path: PPB=4 pairs per block for decode,
  // PPB=1 for prefill (grid already saturates GPU).
  static constexpr int pairs_per_block_prefill = 1;
  static constexpr int pairs_per_block_decode = 4;
  static constexpr int decode_threshold = 32;

  // Pipeline depth: 3 stages on sm_90 decode (216 KB / 228 KB = 95%),
  // 2 stages for prefill (36 KB, leaves room for occupancy).
  static constexpr int num_stages_default = 2;
  static constexpr int num_stages_extended = 3;

  // Shared memory budget (decode, PPB=4, 3 stages, RANK_TILE=8, fp16):
  //   X: 3 * 4 * 1024 * 2 =  24 KB
  //   W: 3 * 4 * 8 * 1024 * 2 = 192 KB
  //   y: 4 * 8 * 4 * 4 =  512 B
  //   Total: ~216 KB (fits 228 KB on H100/H200)
};
"""

_CUDA_SOURCE = r"""
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <cuda/pipeline>

// Get the current CUDA stream. In TVM-FFI context, the stream is set by the
// framework before kernel dispatch. We use the default stream (0) which maps
// to the current stream in per-thread default stream mode.
#define BGMV_MOE_GET_STREAM() 0

#include "vec_dtypes.cuh"
#include "kernel_config.h"

using namespace flashinfer;

namespace cg = cooperative_groups;

// ============================================================
// MoE BGMV Shrink Sliced Kernel
//
// Optimizations:
//   1. RANK_TILE tiling — reuse X tile across RANK_TILE weight rows
//   2. Multi-pair — PPB pairs per block (PPB=4 decode, PPB=1 prefill)
//   3. Deep pipeline — NUM_STAGES async pipeline stages (3 decode, 2 prefill)
//
// Uses dynamic shared memory so that large configurations compile for all archs.
// The host wrapper calls cudaFuncSetAttribute on sm_80+ to raise the limit.
// ============================================================
template <int feat_in, int feat_out, int RANK_TILE, int PAIRS_PER_BLOCK, int NUM_STAGES,
          size_t vec_size, size_t X_copy_size, size_t W_copy_size, int tx, int ty, typename in_T,
          typename out_T, typename W_T>
__global__ void moe_bgmv_shrink_sliced_kernel(
    out_T* __restrict__ Y, const in_T* __restrict__ X, W_T** __restrict__ w_ptr,
    const int64_t* __restrict__ sorted_token_ids, const int64_t* __restrict__ expert_ids,
    const int64_t* __restrict__ lora_indices, int64_t num_pairs, int64_t num_experts,
    int64_t num_tokens, int64_t lora_stride, float scale) {
  const int slice_id = blockIdx.z;
  const int pair_block_idx = blockIdx.x;
  const int rank_tile_idx = blockIdx.y;
  const int j0 = rank_tile_idx * RANK_TILE;
  const int p0 = pair_block_idx * PAIRS_PER_BLOCK;

  auto block = cg::this_thread_block();
  constexpr size_t tile_size = tx * ty * vec_size;
  constexpr size_t num_tiles = (feat_in + tile_size - 1) / tile_size;

  // Per-pair metadata
  const in_T* X_tok[PAIRS_PER_BLOCK];
  const W_T* W_base[PAIRS_PER_BLOCK];
  bool pair_valid[PAIRS_PER_BLOCK];

#pragma unroll
  for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
    const int pair_idx = p0 + pp;
    if (pair_idx < num_pairs) {
      const int64_t token_idx = sorted_token_ids[pair_idx];
      if (token_idx >= 0 && token_idx < num_tokens) {
        const int64_t eid = expert_ids[pair_idx];
        const int64_t lid = lora_indices[token_idx];
        if (lid >= 0) {
          X_tok[pp] = X + token_idx * feat_in;
          W_base[pp] = w_ptr[slice_id * num_experts + eid] + lid * lora_stride + j0 * feat_in;
          pair_valid[pp] = true;
          continue;
        }
      }
    }
    X_tok[pp] = nullptr;
    W_base[pp] = nullptr;
    pair_valid[pp] = false;
  }

  bool any_valid = false;
#pragma unroll
  for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) any_valid |= pair_valid[pp];
  if (!any_valid) return;

  // Dynamic shared memory layout
  extern __shared__ char smem[];
  constexpr size_t x_elems = NUM_STAGES * PAIRS_PER_BLOCK * tile_size;
  constexpr size_t w_elems = NUM_STAGES * PAIRS_PER_BLOCK * RANK_TILE * tile_size;
  in_T* X_shared = reinterpret_cast<in_T*>(smem);
  W_T* W_shared = reinterpret_cast<W_T*>(smem + x_elems * sizeof(in_T));
  float* y_warpwise =
      reinterpret_cast<float*>(smem + x_elems * sizeof(in_T) + w_elems * sizeof(W_T));

  auto pipe = cuda::make_pipeline();
  const size_t toff = (threadIdx.y * tx + threadIdx.x) * vec_size;

  float y_acc[PAIRS_PER_BLOCK][RANK_TILE];
#pragma unroll
  for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp)
#pragma unroll
    for (int r = 0; r < RANK_TILE; ++r) y_acc[pp][r] = 0.f;

  vec_t<in_T, vec_size> x_vec;
  vec_t<W_T, vec_size> w_vec;

  // Prologue: fill pipeline
  constexpr size_t pro = (num_tiles < NUM_STAGES) ? num_tiles : NUM_STAGES;
#pragma unroll
  for (size_t t = 0; t < pro; ++t) {
    const size_t s = t % NUM_STAGES;
    const size_t tb = t * tile_size;
    pipe.producer_acquire();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (pair_valid[pp] && tb + toff < feat_in) {
        cuda::memcpy_async(X_shared + (s * PAIRS_PER_BLOCK + pp) * tile_size + toff,
                           X_tok[pp] + tb + toff, cuda::aligned_size_t<X_copy_size>(X_copy_size),
                           pipe);
#pragma unroll
        for (int r = 0; r < RANK_TILE; ++r)
          if (j0 + r < feat_out)
            cuda::memcpy_async(
                W_shared + ((s * PAIRS_PER_BLOCK + pp) * RANK_TILE + r) * tile_size + toff,
                W_base[pp] + r * feat_in + tb + toff,
                cuda::aligned_size_t<W_copy_size>(W_copy_size), pipe);
      }
    }
    pipe.producer_commit();
  }

  // Main loop
  for (size_t t = pro; t < num_tiles; ++t) {
    const size_t cs = (t - pro) % NUM_STAGES;
    pipe.consumer_wait();
    block.sync();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (!pair_valid[pp]) continue;
      x_vec.load(X_shared + (cs * PAIRS_PER_BLOCK + pp) * tile_size + toff);
#pragma unroll
      for (int r = 0; r < RANK_TILE; ++r) {
        if (j0 + r < feat_out) {
          w_vec.load(W_shared + ((cs * PAIRS_PER_BLOCK + pp) * RANK_TILE + r) * tile_size + toff);
          float sum = 0.f;
#pragma unroll
          for (size_t i = 0; i < vec_size; ++i)
            sum += to_float(w_vec[i]) * to_float(x_vec[i]) * scale;
#pragma unroll
          for (size_t off = tx / 2; off > 0; off /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, off);
          if (threadIdx.x == 0) y_warpwise[pp * RANK_TILE * ty + r * ty + threadIdx.y] = sum;
        }
      }
    }
    block.sync();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (!pair_valid[pp]) continue;
#pragma unroll
      for (int r = 0; r < RANK_TILE; ++r)
        if (j0 + r < feat_out) {
          float v = 0.f;
          for (int w = 0; w < ty; ++w) v += y_warpwise[pp * RANK_TILE * ty + r * ty + w];
          y_acc[pp][r] += v;
        }
    }
    block.sync();
    pipe.consumer_release();

    // Load next tile
    const size_t ls = t % NUM_STAGES;
    const size_t tb = t * tile_size;
    pipe.producer_acquire();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (pair_valid[pp] && tb + toff < feat_in) {
        cuda::memcpy_async(X_shared + (ls * PAIRS_PER_BLOCK + pp) * tile_size + toff,
                           X_tok[pp] + tb + toff, cuda::aligned_size_t<X_copy_size>(X_copy_size),
                           pipe);
#pragma unroll
        for (int r = 0; r < RANK_TILE; ++r)
          if (j0 + r < feat_out)
            cuda::memcpy_async(
                W_shared + ((ls * PAIRS_PER_BLOCK + pp) * RANK_TILE + r) * tile_size + toff,
                W_base[pp] + r * feat_in + tb + toff,
                cuda::aligned_size_t<W_copy_size>(W_copy_size), pipe);
      }
    }
    pipe.producer_commit();
  }

  // Epilogue: drain remaining pipeline stages
  for (size_t t = (num_tiles > pro ? num_tiles - pro : 0); t < num_tiles; ++t) {
    const size_t cs = t % NUM_STAGES;
    const size_t ts = t * tile_size;
    pipe.consumer_wait();
    block.sync();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (!pair_valid[pp]) continue;
      x_vec.load(X_shared + (cs * PAIRS_PER_BLOCK + pp) * tile_size + toff);
#pragma unroll
      for (int r = 0; r < RANK_TILE; ++r) {
        if (j0 + r < feat_out) {
          w_vec.load(W_shared + ((cs * PAIRS_PER_BLOCK + pp) * RANK_TILE + r) * tile_size + toff);
          float sum = 0.f;
#pragma unroll
          for (size_t i = 0; i < vec_size; ++i)
            sum += to_float(w_vec[i]) * to_float(x_vec[i]) * scale;
#pragma unroll
          for (size_t off = tx / 2; off > 0; off /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, off);
          if (threadIdx.x == 0) {
            if (t == num_tiles - 1) sum = (ts + threadIdx.y * tx * vec_size < feat_in) ? sum : 0.f;
            y_warpwise[pp * RANK_TILE * ty + r * ty + threadIdx.y] = sum;
          }
        }
      }
    }
    block.sync();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (!pair_valid[pp]) continue;
#pragma unroll
      for (int r = 0; r < RANK_TILE; ++r)
        if (j0 + r < feat_out) {
          float v = 0.f;
          for (int w = 0; w < ty; ++w) v += y_warpwise[pp * RANK_TILE * ty + r * ty + w];
          y_acc[pp][r] += v;
        }
    }
    block.sync();
    pipe.consumer_release();
  }

  // Write results
  if (block.thread_rank() == 0) {
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (!pair_valid[pp]) continue;
#pragma unroll
      for (int r = 0; r < RANK_TILE; ++r)
        if (j0 + r < feat_out)
          Y[slice_id * num_pairs * feat_out + (p0 + pp) * feat_out + j0 + r] = from_float<out_T>(
              to_float(Y[slice_id * num_pairs * feat_out + (p0 + pp) * feat_out + j0 + r]) +
              y_acc[pp][r]);
    }
  }
}

// ============================================================
// Host-side dispatch: Shrink
// ============================================================

template <int feat_in, int feat_out, typename in_T, typename out_T, typename W_T>
void moe_bgmv_shrink_sliced(out_T* __restrict__ Y, const in_T* __restrict__ X,
                            W_T** __restrict__ w_ptr, const int64_t* sorted_token_ids,
                            const int64_t* expert_ids, const int64_t* lora_indices,
                            int64_t num_pairs, int64_t num_slices, int64_t num_experts,
                            int64_t num_tokens, int64_t lora_stride, float scale) {
  // Use the current CUDA stream
  const cudaStream_t stream = BGMV_MOE_GET_STREAM();

  constexpr int cfg_tx = MoeShrinkKernelConfig::tx;
  constexpr int cfg_ty = MoeShrinkKernelConfig::ty;
  constexpr int RT = MoeShrinkKernelConfig::rank_tile;
  constexpr int gy = (feat_out + RT - 1) / RT;
  constexpr size_t fvs = MoeShrinkKernelConfig::vec_size;

  // Runtime: detect sm_80+ for extended shared memory
  int dev;
  cudaGetDevice(&dev);
  int sm_major = 0;
  cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, dev);
  const bool extended = (sm_major >= 9);
  const bool decode = (num_pairs <= MoeShrinkKernelConfig::decode_threshold);

  const int ppb = (extended && decode) ? MoeShrinkKernelConfig::pairs_per_block_decode
                                       : MoeShrinkKernelConfig::pairs_per_block_prefill;
  const int nstg = (extended && decode) ? MoeShrinkKernelConfig::num_stages_extended
                                        : MoeShrinkKernelConfig::num_stages_default;

#define LAUNCH(PPB, NSTG, VS)                                                                  \
  do {                                                                                         \
    constexpr size_t ts = cfg_tx * cfg_ty * (VS);                                              \
    constexpr size_t shmem = (NSTG) * (PPB) * ts * sizeof(in_T) +                              \
                             (NSTG) * (PPB) * RT * ts * sizeof(W_T) +                          \
                             (PPB) * RT * cfg_ty * sizeof(float);                              \
    auto kfn = &moe_bgmv_shrink_sliced_kernel<feat_in, feat_out, RT, (PPB), (NSTG), (VS),      \
                                              (VS) * sizeof(in_T), (VS) * sizeof(W_T), cfg_tx, \
                                              cfg_ty, in_T, out_T, W_T>;                       \
    if constexpr (shmem > 48 * 1024)                                                           \
      cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);      \
    dim3 g((int)((num_pairs + (PPB) - 1) / (PPB)), gy, num_slices);                            \
    kfn<<<g, dim3(cfg_tx, cfg_ty), shmem, stream>>>(Y, X, w_ptr, sorted_token_ids, expert_ids, \
                                                    lora_indices, num_pairs, num_experts,      \
                                                    num_tokens, lora_stride, scale);           \
  } while (0)

#define DISPATCH(VS)             \
  do {                           \
    if (ppb == 4 && nstg == 3) { \
      LAUNCH(4, 3, VS);          \
    } else {                     \
      LAUNCH(1, 2, VS);          \
    }                            \
  } while (0)

  if constexpr (feat_in % (fvs * cfg_tx) == 0) {
    DISPATCH(fvs);
  } else if constexpr (feat_in % (fvs / 2 * cfg_tx) == 0) {
    DISPATCH(fvs / 2);
  } else if constexpr (feat_in % (fvs / 4 * cfg_tx) == 0) {
    DISPATCH(fvs / 4);
  } else if constexpr (feat_in % cfg_tx == 0) {
    DISPATCH(1);
  }

#undef DISPATCH
#undef LAUNCH
}

// ============================================================
// Dimension dispatch
//
// narrow = LoRA rank (8, 16, 32, 64); wide = hidden/intermediate dimension.
//
// Models covered:
//   Qwen3-30B-A3B:              gate_up=(2048,768),  down=(768,2048)
//   Qwen3.5-35B-A3B:            gate_up=(2048,768),  down=(768,2048)
//   Gemma-4-26B-A4B:            gate_up=(2816,2112), down=(2112,2816)
//   Nemotron-Nano-3-30B-A3B:    gate_up=(2688,1856), down=(1856,2688)
//   Nemotron-3-Super-120B-A12B: gate_up=(4096,2688), down=(2688,4096)
//   Large MoE (128 experts):    gate_up=(3072,5888), down=(2944,3072)
//
// TP-sharded dimensions also included. All wide values satisfy wide % 32 == 0.
// ============================================================

// clang-format off
#define FOR_MOE_ALL_WIDE(f, in_T, out_T, W_T, narrow) \
    f(in_T, out_T, W_T, narrow, 384)   \
    f(in_T, out_T, W_T, narrow, 736)   \
    f(in_T, out_T, W_T, narrow, 768)   \
    f(in_T, out_T, W_T, narrow, 1024)  \
    f(in_T, out_T, W_T, narrow, 1344)  \
    f(in_T, out_T, W_T, narrow, 1472)  \
    f(in_T, out_T, W_T, narrow, 1536)  \
    f(in_T, out_T, W_T, narrow, 1856)  \
    f(in_T, out_T, W_T, narrow, 2048)  \
    f(in_T, out_T, W_T, narrow, 2112)  \
    f(in_T, out_T, W_T, narrow, 2688)  \
    f(in_T, out_T, W_T, narrow, 2816)  \
    f(in_T, out_T, W_T, narrow, 2880)  \
    f(in_T, out_T, W_T, narrow, 2944)  \
    f(in_T, out_T, W_T, narrow, 3072)  \
    f(in_T, out_T, W_T, narrow, 4096)  \
    f(in_T, out_T, W_T, narrow, 5120)  \
    f(in_T, out_T, W_T, narrow, 5888)  \
    f(in_T, out_T, W_T, narrow, 7168)  \
    f(in_T, out_T, W_T, narrow, 8192)  \
    f(in_T, out_T, W_T, narrow, 10240) \
    f(in_T, out_T, W_T, narrow, 14336) \
    f(in_T, out_T, W_T, narrow, 16384) \
    f(in_T, out_T, W_T, narrow, 28672)

#define FOR_MOE_ALL_WIDE_NARROW(f, in_T, out_T, W_T) \
    FOR_MOE_ALL_WIDE(f, in_T, out_T, W_T, 8)  \
    FOR_MOE_ALL_WIDE(f, in_T, out_T, W_T, 16) \
    FOR_MOE_ALL_WIDE(f, in_T, out_T, W_T, 32) \
    FOR_MOE_ALL_WIDE(f, in_T, out_T, W_T, 64)
// clang-format on

inline constexpr uint64_t pack_u32(uint32_t a, uint32_t b) {
  return (uint64_t(a) << 32) | uint64_t(b);
}

template <typename T>
inline bool launch_moe_shrink_sliced_kernel(T* Y, const T* X, T** w_ptr,
                                            const int64_t* sorted_token_ids,
                                            const int64_t* expert_ids, const int64_t* lora_indices,
                                            uint32_t feat_in, uint32_t feat_out, int64_t num_pairs,
                                            int64_t num_slices, int64_t num_experts,
                                            int64_t num_tokens, int64_t lora_stride) {
  switch (pack_u32(feat_in, feat_out)) {
#define CASE_MOE_SHRINK(in_T, out_T, W_T, narrow, wide)                                 \
  case pack_u32(wide, narrow):                                                          \
    moe_bgmv_shrink_sliced<wide, narrow, in_T, out_T, W_T>(                             \
        Y, X, w_ptr, sorted_token_ids, expert_ids, lora_indices, num_pairs, num_slices, \
        num_experts, num_tokens, lora_stride, 1.0f);                                    \
    return true;
    FOR_MOE_ALL_WIDE_NARROW(CASE_MOE_SHRINK, T, T, T)
#undef CASE_MOE_SHRINK
    default:
      return false;
  }
}

// ============================================================
// Torch entry point
// ============================================================

void bgmv_moe_shrink(at::Tensor y, at::Tensor x, at::Tensor w_ptr, at::Tensor sorted_token_ids,
                     at::Tensor expert_ids, at::Tensor lora_indices, int64_t lora_stride) {
  TORCH_CHECK(y.dim() == 3);
  TORCH_CHECK(x.dim() == 2);
  TORCH_CHECK(w_ptr.dim() == 2);

  int64_t num_slices = y.size(0);
  int64_t num_pairs = sorted_token_ids.size(0);
  int64_t num_tokens = lora_indices.size(0);
  int64_t feat_in = x.size(1);
  int64_t feat_out = y.size(2);
  int64_t num_experts = w_ptr.size(1);

  TORCH_CHECK(w_ptr.size(0) == num_slices, "w_ptr slice dim mismatch");
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kLong, "sorted_token_ids must be int64");
  TORCH_CHECK(expert_ids.scalar_type() == at::kLong, "expert_ids must be int64");
  TORCH_CHECK(w_ptr.scalar_type() == at::kLong, "w_ptr must be int64");
  TORCH_CHECK(lora_indices.scalar_type() == at::kLong, "lora_indices must be int64");

  bool ok = false;
  if (x.scalar_type() == at::kHalf) {
    ok = launch_moe_shrink_sliced_kernel<half>(
        static_cast<half*>(y.data_ptr()), static_cast<const half*>(x.data_ptr()),
        reinterpret_cast<half**>(static_cast<int64_t*>(w_ptr.data_ptr())),
        static_cast<const int64_t*>(sorted_token_ids.data_ptr()),
        static_cast<const int64_t*>(expert_ids.data_ptr()),
        static_cast<const int64_t*>(lora_indices.data_ptr()), feat_in, feat_out, num_pairs,
        num_slices, num_experts, num_tokens, lora_stride);
  } else if (x.scalar_type() == at::kBFloat16) {
    ok = launch_moe_shrink_sliced_kernel<__nv_bfloat16>(
        static_cast<__nv_bfloat16*>(y.data_ptr()), static_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16**>(static_cast<int64_t*>(w_ptr.data_ptr())),
        static_cast<const int64_t*>(sorted_token_ids.data_ptr()),
        static_cast<const int64_t*>(expert_ids.data_ptr()),
        static_cast<const int64_t*>(lora_indices.data_ptr()), feat_in, feat_out, num_pairs,
        num_slices, num_experts, num_tokens, lora_stride);
  } else {
    TORCH_CHECK(false, "bgmv_moe_shrink supports fp16/bf16 only");
  }

  TORCH_CHECK(ok, "BGMV MoE shrink failed. feat_in=", feat_in, " feat_out=", feat_out,
              ". Dimension pair not compiled.");
}
"""


# Declaration for the pybind glue, which is compiled as a separate C++ TU.
_CPP_DECL = r"""
#include <torch/extension.h>

void bgmv_moe_shrink(at::Tensor y, at::Tensor x, at::Tensor w_ptr, at::Tensor sorted_token_ids,
                     at::Tensor expert_ids, at::Tensor lora_indices, int64_t lora_stride);
"""


@functools.cache
def _mod():
    import os
    import tempfile

    inc = os.path.join(tempfile.gettempdir(), "bgmv_moe_shrink_inc")
    os.makedirs(inc, exist_ok=True)
    for fname, text in (
        ("vec_dtypes.cuh", _VEC_DTYPES),
        ("kernel_config.h", _KERNEL_CONFIG),
    ):
        path = os.path.join(inc, fname)
        with open(path, "w") as f:
            f.write(text)

    return load_inline(
        name="bgmv_moe_shrink_ext",
        cpp_sources=_CPP_DECL,
        cuda_sources=_CUDA_SOURCE,
        functions=["bgmv_moe_shrink"],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            f"-I{inc}",
        ],
        verbose=False,
    )


def optimized_impl(
    *,
    x: torch.Tensor,
    lora_a_weights: List[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    lora_indices: torch.Tensor,
    num_experts: int,
    rank: int,
    w_ptr: torch.Tensor,
    lora_stride: int,
) -> torch.Tensor:
    """
    MoE LoRA shrink: project input through LoRA-A matrices.

    For each (token, expert) pair, computes:
        y[slice, pair, rank] += x[token] @ lora_a[expert, lora_id, :, :]

    w_ptr is the [num_slices, num_experts] pointer table over lora_a_weights and
    lora_stride the element stride between adapters; both are built once by the
    caller, matching the PR benchmark, which fills them before its timed region.

    Returns: [num_slices, num_pairs, rank]
    """
    mod = _mod()

    num_slices = len(lora_a_weights)
    num_pairs = sorted_token_ids.size(0)
    rank = lora_a_weights[0].size(2)
    device = x.device
    dtype = x.dtype

    y = torch.zeros(num_slices, num_pairs, rank, dtype=dtype, device=device)
    mod.bgmv_moe_shrink(
        y,
        x,
        w_ptr,
        sorted_token_ids,
        expert_ids,
        lora_indices,
        lora_stride,
    )
    return y
