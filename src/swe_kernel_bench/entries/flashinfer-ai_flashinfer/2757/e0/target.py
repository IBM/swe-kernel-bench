# Upstream legal notices.
# Copyright (c) 2025 by FlashInfer team.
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

"""Vectorized CUDA NVFP4 KV cache dequantization kernel."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SOURCE = r"""
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <type_traits>

// Number of elements per block scale group
constexpr int NVFP4_BLOCK_SIZE = 16;

// E2M1 lookup table
__device__ __constant__ float E2M1_LUT[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,
                                              4.0f,  6.0f,  -0.0f, -0.5f, -1.0f, -1.5f,
                                              -2.0f, -3.0f, -4.0f, -6.0f};

// Dequantize 4 FP4 values (packed in uint16_t) to float2x2
__device__ __forceinline__ void dequant_fp4x4_to_float2x2(uint16_t packed_fp4, float scale_0,
                                                          float scale_1, float global_scale,
                                                          float2& out0, float2& out1) {
  uint8_t fp4_0 = (packed_fp4 >> 0) & 0xF;
  uint8_t fp4_1 = (packed_fp4 >> 4) & 0xF;
  uint8_t fp4_2 = (packed_fp4 >> 8) & 0xF;
  uint8_t fp4_3 = (packed_fp4 >> 12) & 0xF;

  out0.x = E2M1_LUT[fp4_0] * scale_0 * global_scale;
  out0.y = E2M1_LUT[fp4_1] * scale_0 * global_scale;
  out1.x = E2M1_LUT[fp4_2] * scale_1 * global_scale;
  out1.y = E2M1_LUT[fp4_3] * scale_1 * global_scale;
}

template <typename OutType, int BLOCK_SIZE = 128, int ELTS_PER_THREAD = 16>
__global__ void nvfp4_dequant_vectorized_kernel(const uint8_t* __restrict__ fp4_data,
                                                const uint8_t* __restrict__ block_scales,
                                                const float* __restrict__ global_scale_ptr,
                                                OutType* __restrict__ output, const int M,
                                                const int K) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;

  if (row >= M) return;

  extern __shared__ uint8_t smem[];
  float& global_scale = *reinterpret_cast<float*>(smem);
  // smem_scales starts after global_scale (aligned to 4 bytes)
  uint8_t* smem_scales = smem + sizeof(float);

  if (tid == 0) {
    global_scale = *global_scale_ptr;
  }

  const int K_scales = K / NVFP4_BLOCK_SIZE;
  const int K_packed = K / 2;

  for (int i = tid; i < K_scales; i += BLOCK_SIZE) {
    smem_scales[i] = block_scales[row * K_scales + i];
  }
  __syncthreads();

  constexpr int PACKED_PER_THREAD = ELTS_PER_THREAD / 2;
  const int elts_per_block = BLOCK_SIZE * ELTS_PER_THREAD;

  const uint8_t* row_fp4 = fp4_data + row * K_packed;
  OutType* row_output = output + row * K;

  for (int base_col = 0; base_col < K; base_col += elts_per_block) {
    const int col_start = base_col + tid * ELTS_PER_THREAD;

    if (col_start >= K) break;

#pragma unroll
    for (int i = 0; i < PACKED_PER_THREAD / 2; ++i) {
      const int col = col_start + i * 4;
      if (col + 3 >= K) break;

      const int packed_idx = col / 2;
      uint16_t packed_fp4 = *reinterpret_cast<const uint16_t*>(&row_fp4[packed_idx]);

      const int scale_idx_0 = col / NVFP4_BLOCK_SIZE;
      const int scale_idx_1 = (col + 2) / NVFP4_BLOCK_SIZE;

      const uint8_t scale_fp8_0 = smem_scales[scale_idx_0];
      const uint8_t scale_fp8_1 = smem_scales[scale_idx_1];

      const float scale_0 =
          static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&scale_fp8_0));
      const float scale_1 =
          static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&scale_fp8_1));

      float2 out0, out1;
      dequant_fp4x4_to_float2x2(packed_fp4, scale_0, scale_1, global_scale, out0, out1);

      if constexpr (std::is_same_v<OutType, __nv_bfloat16>) {
        __nv_bfloat162 bf16_0 = __float22bfloat162_rn(out0);
        __nv_bfloat162 bf16_1 = __float22bfloat162_rn(out1);

        *reinterpret_cast<__nv_bfloat162*>(&row_output[col]) = bf16_0;
        *reinterpret_cast<__nv_bfloat162*>(&row_output[col + 2]) = bf16_1;
      } else if constexpr (std::is_same_v<OutType, half>) {
        half2 h2_0 = __float22half2_rn(out0);
        half2 h2_1 = __float22half2_rn(out1);

        *reinterpret_cast<half2*>(&row_output[col]) = h2_0;
        *reinterpret_cast<half2*>(&row_output[col + 2]) = h2_1;
      }
    }
  }
}

void nvfp4_kv_dequant(at::Tensor fp4_data, at::Tensor block_scales, at::Tensor global_scale,
                      at::Tensor output) {
  const int M = fp4_data.size(0);
  const int K = fp4_data.size(1) * 2;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  const float* scale_ptr = static_cast<const float*>(global_scale.data_ptr());

  constexpr int BLOCK_SIZE = 128;
  dim3 grid(M);
  dim3 block(BLOCK_SIZE);

  constexpr int ELTS_PER_THREAD = 16;
  const size_t smem_size = sizeof(float) + static_cast<size_t>(K / NVFP4_BLOCK_SIZE);

  if (output.scalar_type() == at::ScalarType::BFloat16) {
    nvfp4_dequant_vectorized_kernel<__nv_bfloat16, BLOCK_SIZE, ELTS_PER_THREAD>
        <<<grid, block, smem_size, stream>>>(
            static_cast<const uint8_t*>(fp4_data.data_ptr()),
            static_cast<const uint8_t*>(block_scales.data_ptr()), scale_ptr,
            static_cast<__nv_bfloat16*>(output.data_ptr()), M, K);
  } else {
    nvfp4_dequant_vectorized_kernel<half, BLOCK_SIZE, ELTS_PER_THREAD>
        <<<grid, block, smem_size, stream>>>(
            static_cast<const uint8_t*>(fp4_data.data_ptr()),
            static_cast<const uint8_t*>(block_scales.data_ptr()), scale_ptr,
            static_cast<half*>(output.data_ptr()), M, K);
  }
}
"""

_CPP_SOURCE = r"""
void nvfp4_kv_dequant(at::Tensor fp4_data, at::Tensor block_scales, at::Tensor global_scale,
                      at::Tensor output);
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = load_inline(
            name="fp4_kv_dequant_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["nvfp4_kv_dequant"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _module


_NVFP4_BLOCK_SIZE = 16


def optimized_impl(
    *,
    fp4_data: torch.Tensor,
    block_scales: torch.Tensor,
    global_scale: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    M = fp4_data.size(0)
    K = fp4_data.size(1) * 2
    output = torch.empty((M, K), dtype=output_dtype, device=fp4_data.device)
    _get_module().nvfp4_kv_dequant(
        fp4_data.contiguous(), block_scales.contiguous(), global_scale, output
    )
    return output
