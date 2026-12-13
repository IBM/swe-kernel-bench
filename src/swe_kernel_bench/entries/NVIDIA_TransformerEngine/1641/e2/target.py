# Upstream legal notices.
# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Cast a shard of a master weight into a 2D block-scaled FP8 buffer."""

import os

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>

namespace {

template <int BYTES>
struct BytesToType {};

template <>
struct BytesToType<16> {
  using Type = uint4;
};

template <>
struct BytesToType<8> {
  using Type = uint64_t;
};

template <>
struct BytesToType<4> {
  using Type = uint32_t;
};

template <>
struct BytesToType<2> {
  using Type = uint16_t;
};

template <>
struct BytesToType<1> {
  using Type = uint8_t;
};

template <typename Elt_type, uint32_t NUM_ELT>
struct Vec {
  enum { BYTES = NUM_ELT * sizeof(Elt_type) };

  using Vec_type = typename BytesToType<BYTES>::Type;
  using type = Elt_type;

  using Alias_type = union {
    Vec_type vec;
    Elt_type elt[NUM_ELT];
  };

  Alias_type data;

  // Pointer is cast to vector type
  inline __device__ void store_to(void *base_ptr, size_t idx = 0) const {
    static_cast<Vec_type *>(base_ptr)[idx] = this->data.vec;
  }

  // Pointer is cast to element type. Stores min(count, NUM_ELT) elements.
  inline __device__ void store_to_elts(void *base_ptr, size_t idx = 0,
                                       size_t count = NUM_ELT) const {
    Elt_type *elt_ptr = static_cast<Elt_type *>(base_ptr) + idx;
    if (count < NUM_ELT || reinterpret_cast<uint64_t>(elt_ptr) % BYTES != 0) {
#pragma unroll
      for (int it = 0; it < NUM_ELT; it++) {
        if (it < count) {
          elt_ptr[it] = this->data.elt[it];
        }
      }
    } else {
      this->store_to(elt_ptr);
    }
  }
};

// torch's cpp_extension build defines __CUDA_NO_BFLOAT16_CONVERSIONS__, which removes the
// implicit __nv_bfloat16 -> float conversion the static_cast below relies on. Route it through
// __bfloat162float, which is the same hardware conversion.
template <typename IType>
inline __device__ float to_float(const IType &x) {
  return static_cast<float>(x);
}

template <>
inline __device__ float to_float<__nv_bfloat16>(const __nv_bfloat16 &x) {
  return __bfloat162float(x);
}

constexpr int kTileDim = 128;
constexpr int kThreadsPerBlock = 256;

template <typename IType, typename OType, bool kWidthAligned>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fp8_block_scaling_partial_cast_kernel(const IType *input, OType *output, const float *scale_ptr,
                                          const size_t scale_stride_h, const size_t scale_stride_w,
                                          const size_t h, const size_t w, const size_t start_offset,
                                          const size_t len) {
  static_assert(sizeof(OType) == 1);
  constexpr int kNumOutputElemsPerBank = 4 / sizeof(OType);
  constexpr int kThreadsPerWarp = 32;
  constexpr int kLoopsPerRow = kTileDim / kThreadsPerWarp;
  constexpr int kNumWarps = kThreadsPerBlock / kThreadsPerWarp;
  constexpr int kRowsPerWarp = kTileDim / kNumWarps;

  __shared__ OType smem[kTileDim][kTileDim + kNumOutputElemsPerBank];

  const int tile_w = blockIdx.x;
  const int tile_h = blockIdx.y;
  const size_t end_offset = start_offset + len;
  const IType *input_minus_offset = input - start_offset;
  OType *output_minus_offset = output - start_offset;

  const float scale = scale_ptr[tile_h * scale_stride_h + tile_w * scale_stride_w];

  // Load input data into shared memory
  bool skip_store = true;
  for (int i = 0; i < kRowsPerWarp; ++i) {
    for (int j = 0; j < kLoopsPerRow; ++j) {
      const int h_in_smem = threadIdx.x / kThreadsPerWarp * kRowsPerWarp + i;
      const int w_in_smem = threadIdx.x % kThreadsPerWarp + kThreadsPerWarp * j;
      const int h_in_input = tile_h * kTileDim + h_in_smem;
      const int w_in_input = tile_w * kTileDim + w_in_smem;
      const size_t idx_in_input = static_cast<size_t>(h_in_input) * w + w_in_input;
      if (h_in_input < h && w_in_input < w && idx_in_input >= start_offset &&
          idx_in_input < end_offset) {
        float inp = to_float(input_minus_offset[idx_in_input]) * scale;
        smem[h_in_smem][w_in_smem] = static_cast<OType>(inp);
        skip_store = false;
      }
    }
  }

  for (int delta = kThreadsPerWarp / 2; delta > 0; delta /= 2) {
    bool other_skip_store = __shfl_down_sync(0xFFFFFFFF, skip_store, delta);
    skip_store = skip_store && other_skip_store;
  }
  skip_store = __shfl_sync(0xFFFFFFFF, skip_store, 0);
  if (skip_store) {
    return;
  }

  // Store the casted data into the output.
  // Note that this store operation might write "out-of-bounds", but it is intentional:
  //   1. The "out-of-bounds" here only crosses the boundary of the "local shard" (i.e., the region
  //      from start_offset to end_offset), not the boundary of the entire output memory. Therefore,
  //      this out-of-bounds write will not cause illegal memory access.
  //   2. We assume that the subsequent all-gather operation happens in-place, so any parts that
  //      should not be updated here will be overwritten by the all-gather.
  // This tricky approach allows us to avoid checking whether each output index falls within
  // [start, end), resulting in a significant performance improvement.
  Vec<OType, kNumOutputElemsPerBank> vec_output;
  for (int i = 0; i < kRowsPerWarp; ++i) {
    const int row_in_smem = threadIdx.x / kThreadsPerWarp * kRowsPerWarp + i;
    const int col_in_smem = threadIdx.x % kThreadsPerWarp * kNumOutputElemsPerBank;
    for (int j = 0; j < kNumOutputElemsPerBank; ++j) {
      vec_output.data.elt[j] = smem[row_in_smem][col_in_smem + j];
    }
    const int row_in_output = tile_h * kTileDim + row_in_smem;
    const int col_in_output = tile_w * kTileDim + col_in_smem;
    const size_t idx_in_output = static_cast<size_t>(row_in_output) * w + col_in_output;
    if (row_in_output < h) {
      if constexpr (kWidthAligned) {
        vec_output.store_to(output_minus_offset + idx_in_output);
      } else {
        int num = min(static_cast<size_t>(kNumOutputElemsPerBank),
                      static_cast<size_t>(col_in_output < w ? w - col_in_output : 0));
        vec_output.store_to_elts(output_minus_offset, idx_in_output, num);
      }
    }
  }
}

template <typename IType, typename OType>
void launch_aligned_switch(const at::Tensor &inp, at::Tensor out, const at::Tensor &scale, size_t h,
                           size_t w, size_t start_offset, size_t len, dim3 grid,
                           cudaStream_t stream) {
  const size_t scale_stride_h = scale.stride(0);
  const size_t scale_stride_w = scale.stride(1);
  const IType *inp_ptr = reinterpret_cast<const IType *>(inp.data_ptr());
  OType *out_ptr = reinterpret_cast<OType *>(out.data_ptr());
  if (w % kTileDim == 0) {
    fp8_block_scaling_partial_cast_kernel<IType, OType, true>
        <<<grid, kThreadsPerBlock, 0, stream>>>(inp_ptr, out_ptr, scale.data_ptr<float>(),
                                                scale_stride_h, scale_stride_w, h, w, start_offset,
                                                len);
  } else {
    fp8_block_scaling_partial_cast_kernel<IType, OType, false>
        <<<grid, kThreadsPerBlock, 0, stream>>>(inp_ptr, out_ptr, scale.data_ptr<float>(),
                                                scale_stride_h, scale_stride_w, h, w, start_offset,
                                                len);
  }
}

}  // namespace

void fp8_block_scaling_partial_cast(const at::Tensor &inp, at::Tensor out, const at::Tensor &scale,
                                    size_t h, size_t w, size_t start_offset, size_t block_len,
                                    bool e5m2) {
  TORCH_CHECK(block_len == 128, "Currently only support block_len = 128");
  TORCH_CHECK(scale.dim() == 2, "scale must be a 2D tensor");
  TORCH_CHECK(scale.scalar_type() == at::ScalarType::Float, "scale must be a float tensor");
  TORCH_CHECK(
      inp.scalar_type() == at::ScalarType::Float || inp.scalar_type() == at::ScalarType::BFloat16,
      "input must be a float or bfloat16 tensor");
  TORCH_CHECK(out.scalar_type() == at::ScalarType::Byte, "output must be a uint8 tensor");

  size_t len = inp.numel();

  assert(h > 0 && w > 0);
  assert(start_offset < h * w);
  assert(start_offset + len <= h * w);

  size_t blocks_x = (w + kTileDim - 1) / kTileDim;
  size_t blocks_y = (h + kTileDim - 1) / kTileDim;
  assert(blocks_x <= std::numeric_limits<unsigned int>::max());
  assert(blocks_y <= std::numeric_limits<unsigned int>::max());
  dim3 grid(blocks_x, blocks_y);

  auto stream = c10::cuda::getCurrentCUDAStream();

  if (inp.scalar_type() == at::ScalarType::Float) {
    if (e5m2) {
      launch_aligned_switch<float, __nv_fp8_e5m2>(inp, out, scale, h, w, start_offset, len, grid,
                                                  stream);
    } else {
      launch_aligned_switch<float, __nv_fp8_e4m3>(inp, out, scale, h, w, start_offset, len, grid,
                                                  stream);
    }
  } else {
    if (e5m2) {
      launch_aligned_switch<__nv_bfloat16, __nv_fp8_e5m2>(inp, out, scale, h, w, start_offset, len,
                                                          grid, stream);
    } else {
      launch_aligned_switch<__nv_bfloat16, __nv_fp8_e4m3>(inp, out, scale, h, w, start_offset, len,
                                                          grid, stream);
    }
  }
}
"""

_CPP_SRC = r"""
void fp8_block_scaling_partial_cast(const at::Tensor &inp, at::Tensor out, const at::Tensor &scale,
                                    size_t h, size_t w, size_t start_offset, size_t block_len,
                                    bool e5m2);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="fp8_block_scaling_partial_cast_ext",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["fp8_block_scaling_partial_cast"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _MODULE


BLOCK_LEN = 128


def optimized_impl(*, master_weight, output_buffer, scale, h, w, start_offset, e5m2):
    module = _get_module()
    length = master_weight.numel()
    out_shard = output_buffer[start_offset : start_offset + length]
    module.fp8_block_scaling_partial_cast(
        master_weight, out_shard, scale, h, w, start_offset, BLOCK_LEN, e5m2
    )
    return out_shard
