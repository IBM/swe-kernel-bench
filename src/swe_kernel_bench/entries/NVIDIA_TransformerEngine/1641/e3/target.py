# Upstream legal notices.
# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""CUDA kernel computing the per-128x128-block amax of the in-shard part of a master weight."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SOURCE = r"""
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <limits>

constexpr int kTileDim = 128;
constexpr int kThreadsPerBlock = 256;

template <typename IType>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fp8_block_scaling_compute_partial_amax_kernel(const IType *input, float *amax_ptr,
                                                  const size_t amax_stride_h,
                                                  const size_t amax_stride_w, const size_t h,
                                                  const size_t w, const size_t start_offset,
                                                  const size_t len) {
  constexpr int kThreadsPerWarp = 32;
  constexpr int kLoopsPerRow = kTileDim / kThreadsPerWarp;
  constexpr int kNumWarps = kThreadsPerBlock / kThreadsPerWarp;
  constexpr int kLoopsPerCol = kTileDim / kNumWarps;

  const int tile_col = blockIdx.x;
  const int tile_row = blockIdx.y;
  const size_t end_offset = start_offset + len;
  const IType *input_minus_offset = input - start_offset;

  __shared__ float smem[kNumWarps];
  float amax = 0.0f;

  for (int loop_col = 0; loop_col < kLoopsPerCol; ++loop_col) {
    size_t r = tile_row * kTileDim + loop_col * kNumWarps + threadIdx.x / kThreadsPerWarp;
    for (int loop_row = 0; loop_row < kLoopsPerRow; ++loop_row) {
      size_t c = tile_col * kTileDim + loop_row * kThreadsPerWarp + (threadIdx.x % kThreadsPerWarp);
      size_t idx = r * w + c;
      if (r < h && c < w && idx >= start_offset && idx < end_offset) {
        float other_amax = fabs(static_cast<float>(input_minus_offset[idx]));
        __builtin_assume(amax >= 0);
        __builtin_assume(other_amax >= 0);
        amax = fmaxf(amax, other_amax);
      }
    }
  }

  for (int delta = kThreadsPerWarp / 2; delta > 0; delta /= 2) {
    float other_amax = __shfl_down_sync(0xFFFFFFFF, amax, delta);
    __builtin_assume(amax >= 0);
    __builtin_assume(other_amax >= 0);
    amax = fmaxf(amax, other_amax);
  }

  if (threadIdx.x % kThreadsPerWarp == 0) {
    smem[threadIdx.x / kThreadsPerWarp] = amax;
  }

  __syncthreads();

  if (threadIdx.x == 0) {
    for (int i = 0; i < kNumWarps; ++i) {
      float other_amax = smem[i];
      __builtin_assume(amax >= 0);
      __builtin_assume(other_amax >= 0);
      amax = fmaxf(amax, other_amax);
    }
    amax_ptr[tile_row * amax_stride_h + tile_col * amax_stride_w] = amax;
  }
}

void fp8_block_scaling_compute_partial_amax(const at::Tensor &tensor, at::Tensor amax, int64_t h,
                                            int64_t w, int64_t start_offset, int64_t block_len) {
  TORCH_CHECK(block_len == 128, "Currently only support block_len = 128");
  TORCH_CHECK(amax.dim() == 2, "amax must be a 2D tensor");
  TORCH_CHECK(amax.scalar_type() == at::ScalarType::Float, "amax must be a float tensor");
  TORCH_CHECK(tensor.scalar_type() == at::ScalarType::Float ||
                  tensor.scalar_type() == at::ScalarType::BFloat16,
              "tensor must be a float or bfloat16 tensor");

  size_t amax_stride_h = amax.stride(0);
  size_t amax_stride_w = amax.stride(1);
  size_t len = tensor.numel();

  assert(h > 0 && w > 0);
  assert(static_cast<size_t>(start_offset) < static_cast<size_t>(h) * w);
  assert(static_cast<size_t>(start_offset) + len <= static_cast<size_t>(h) * w);

  size_t blocks_x = (w + kTileDim - 1) / kTileDim;
  size_t blocks_y = (h + kTileDim - 1) / kTileDim;
  assert(blocks_x <= std::numeric_limits<unsigned int>::max());
  assert(blocks_y <= std::numeric_limits<unsigned int>::max());
  dim3 grid(blocks_x, blocks_y);

  auto stream = c10::cuda::getCurrentCUDAStream();

  if (tensor.scalar_type() == at::ScalarType::Float) {
    fp8_block_scaling_compute_partial_amax_kernel<float>
        <<<grid, kThreadsPerBlock, 0, stream>>>(tensor.data_ptr<float>(), amax.data_ptr<float>(),
                                                amax_stride_h, amax_stride_w, h, w, start_offset,
                                                len);
  } else {
    fp8_block_scaling_compute_partial_amax_kernel<at::BFloat16>
        <<<grid, kThreadsPerBlock, 0, stream>>>(tensor.data_ptr<at::BFloat16>(),
                                                amax.data_ptr<float>(), amax_stride_h,
                                                amax_stride_w, h, w, start_offset, len);
  }
}
"""

_CPP_SOURCE = r"""
void fp8_block_scaling_compute_partial_amax(const at::Tensor &tensor, at::Tensor amax, int64_t h,
                                            int64_t w, int64_t start_offset, int64_t block_len);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="fp8_block_scaling_partial_amax_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fp8_block_scaling_compute_partial_amax"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _MODULE


def optimized_impl(*, master_weight, amax, h, w, start_offset, block_len):
    _get_module().fp8_block_scaling_compute_partial_amax(
        master_weight, amax, h, w, start_offset, block_len
    )
    return amax
