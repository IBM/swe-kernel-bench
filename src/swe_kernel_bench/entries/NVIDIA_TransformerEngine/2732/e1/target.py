# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Column-wise MXFP8 scale_inv unswizzle CUDA kernel.

Multi-tile shared-memory staging with a 2D (m-tile x k-tile) grid mapping and per-byte
register recombination, converting the GEMM interleaved 128x4-tile scaling-factor layout
back to compact column-major.
"""

import torch
from torch.utils.cpp_extension import load_inline


CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstdint>

#define DIVUP(x, y) (((x) + ((y) - 1)) / (y))

namespace {

constexpr __device__ __host__ int TB_DIM = 32;
constexpr __device__ __host__ int NEW_SF_TILE_DIM_K = 16;
constexpr __device__ __host__ int N_SF_PER_TD_PER_TILE = 4;

// output is in ~K-major interleaved blocks
constexpr __device__ __host__ int NEW_SF_TILE_DIM_K_I32 = NEW_SF_TILE_DIM_K / 4;
constexpr __device__ __host__ int NEW_SF_TILE_DIM_M_I32 = 32;

template <typename LType>
__device__ inline void regs_unshuffle_with_bit_shifts(LType* regs_vec) {
  // Inverse of regs_shuffle_with_bit_shifts
  // inp, 4-byte chunks [0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15]
  // out, swapping byte to form new 4-byte chunks [0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15]

  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  constexpr int kVectorSize = N_SF_PER_TD_PER_TILE * N_TILE_PER_TD;
  int32_t new_regs[kVectorSize];
  int32_t* regs = reinterpret_cast<int32_t*>(regs_vec);

#pragma unroll
  for (int i = 0; i < N_TILE_PER_TD; i++) {
#pragma unroll
    for (int j = 0; j < N_SF_PER_TD_PER_TILE; j++) {
      new_regs[i + j * N_TILE_PER_TD] =
          ((regs[i * N_SF_PER_TD_PER_TILE + 0] >> 8 * j) & 0xFF) |
          (((regs[i * N_SF_PER_TD_PER_TILE + 1] >> 8 * j) & 0xFF) << 8) |
          (((regs[i * N_SF_PER_TD_PER_TILE + 2] >> 8 * j) & 0xFF) << 16) |
          (((regs[i * N_SF_PER_TD_PER_TILE + 3] >> 8 * j) & 0xFF) << 24);
    }
  }
#pragma unroll
  for (int i = 0; i < kVectorSize; i++) regs[i] = new_regs[i];
}

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__device__ void unswizzle_col_scaling_kernel_impl(const void* input, void* output, const int M,
                                                  const int K, const int bid_x, const int bid_y,
                                                  const int grid_dim_x, const int grid_dim_y) {
  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  constexpr int N_SF_PER_TD = N_TILE_PER_TD * N_SF_PER_TD_PER_TILE;
  constexpr int SF_TILE_SIZE_I32 = SF_TILE_DIM_M * SF_TILE_DIM_K / 4;

  constexpr int SF_TILE_DIM_M_I32 = SF_TILE_DIM_M / 4;
  constexpr int SF_TILE_DIM_K_I32 = SF_TILE_DIM_K;

  const int M_i32 = M / 4;
  const int K_i32 = K;

  int m_tiles_in_tb = N_TILE_PER_TD;
  int k_tiles_in_tb = TB_DIM;
  if (bid_x == grid_dim_x - 1) {
    k_tiles_in_tb = (K_i32 / SF_TILE_DIM_K_I32 - 1) % k_tiles_in_tb + 1;
  }
  if (bid_y == grid_dim_y - 1) {
    m_tiles_in_tb = (M_i32 / SF_TILE_DIM_M_I32 - 1) % m_tiles_in_tb + 1;
  }

  const int32_t* input_i32[N_TILE_PER_TD];
#pragma unroll
  for (int i = 0; i < m_tiles_in_tb; i++) {
    input_i32[i] = reinterpret_cast<const int32_t*>(input) + bid_x * TB_DIM * SF_TILE_SIZE_I32 +
                   (bid_y * N_TILE_PER_TD + i) * SF_TILE_DIM_M_I32 * K_i32;
  }
  const int output_offset =
      bid_x * TB_DIM * SF_TILE_DIM_K_I32 * M_i32 + bid_y * N_TILE_PER_TD * SF_TILE_DIM_M_I32;
  int* output_i32 = reinterpret_cast<int*>(output) + output_offset;

  extern __shared__ int slm[];

  int linear_id = threadIdx.y * blockDim.x + threadIdx.x;
#pragma unroll
  for (int i = 0; i < m_tiles_in_tb; i++) {
    __align__(16) const int4* input_v4i = reinterpret_cast<const int4*>(input_i32[i]);
    __align__(16) int4* slm_v4i =
        reinterpret_cast<int4*>(slm + i * k_tiles_in_tb * SF_TILE_SIZE_I32);
#pragma unroll
    for (int j = linear_id; j < SF_TILE_SIZE_I32 * k_tiles_in_tb / 4;
         j += blockDim.x * blockDim.y) {
      slm_v4i[j] = input_v4i[j];
    }
  }
  __syncthreads();

  LType regs_vec[N_SF_PER_TD_PER_TILE];
  if (threadIdx.x * N_TILE_PER_TD < m_tiles_in_tb * SF_TILE_DIM_M_I32 &&
      threadIdx.y < k_tiles_in_tb) {
    int tM = threadIdx.x * N_SF_PER_TD;
    int* slm_tile = slm + (threadIdx.y * SF_TILE_SIZE_I32 +
                           tM / SF_TILE_DIM_M * k_tiles_in_tb * SF_TILE_SIZE_I32);
#pragma unroll
    for (int i = 0; i < N_SF_PER_TD; i++) {
      reinterpret_cast<int*>(regs_vec)[i] =
          slm_tile[(tM % SF_TILE_DIM_M) / NEW_SF_TILE_DIM_M_I32 +
                   ((tM + i) % NEW_SF_TILE_DIM_M_I32) * NEW_SF_TILE_DIM_K_I32];
    }

    regs_unshuffle_with_bit_shifts(regs_vec);

#pragma unroll
    for (int i = 0; i < N_SF_PER_TD_PER_TILE; i++) {
      const int thread_offset =
          (threadIdx.y * SF_TILE_DIM_K_I32 + i) * M_i32 + threadIdx.x * N_TILE_PER_TD;
      reinterpret_cast<LType*>(output_i32 + thread_offset)[0] = regs_vec[i];
    }
  }
}

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__global__ void __launch_bounds__(TB_DIM* TB_DIM)
    unswizzle_scaling_kernel(const void* input, void* output, const int M, const int K) {
  const int bid_x = blockIdx.x;
  const int bid_y = blockIdx.y;
  const int grid_dim_x = gridDim.x;
  const int grid_dim_y = gridDim.y;
  unswizzle_col_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>(
      input, output, M, K, bid_x, bid_y, grid_dim_x, grid_dim_y);
}

}  // namespace

at::Tensor unswizzle_col_scaling(at::Tensor swizzled, int64_t M_arg, int64_t K_arg) {
  TORCH_CHECK(swizzled.is_cuda(), "input must be a CUDA tensor");
  TORCH_CHECK(swizzled.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(swizzled.scalar_type() == at::kByte, "input must be uint8");

  constexpr int SF_TILE_DIM_M = 128;
  constexpr int SF_TILE_DIM_K = 4;
  const dim3 block_size(TB_DIM, TB_DIM);

  const int m = static_cast<int>(M_arg);
  const int k = static_cast<int>(K_arg);
  TORCH_CHECK(m % SF_TILE_DIM_M == 0, "Output should be padded in M/N dimension!");
  TORCH_CHECK(k % SF_TILE_DIM_K == 0, "Output should be padded in K dimension!");
  TORCH_CHECK(swizzled.numel() == static_cast<int64_t>(m) * k, "unexpected input size");

  auto output = at::empty({static_cast<int64_t>(m) * k}, swizzled.options());
  const void* input_ptr = swizzled.data_ptr();
  void* output_ptr = output.data_ptr();
  const int num_tiles_m = m / SF_TILE_DIM_M;
  const int num_tiles_k = k / SF_TILE_DIM_K;

  auto stream = c10::cuda::getCurrentCUDAStream();

  auto launch_unswizzle = [&](int vec_load_size, const dim3& num_blocks, int slm_size) {
    switch (vec_load_size) {
      case 4:
        C10_CUDA_CHECK(
            cudaFuncSetAttribute(unswizzle_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
        unswizzle_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>
            <<<num_blocks, block_size, slm_size, stream>>>(input_ptr, output_ptr, m, k);
        break;
      case 2:
        C10_CUDA_CHECK(
            cudaFuncSetAttribute(unswizzle_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
        unswizzle_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>
            <<<num_blocks, block_size, slm_size, stream>>>(input_ptr, output_ptr, m, k);
        break;
      case 1:
        C10_CUDA_CHECK(
            cudaFuncSetAttribute(unswizzle_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
        unswizzle_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>
            <<<num_blocks, block_size, slm_size, stream>>>(input_ptr, output_ptr, m, k);
        break;
      default:
        TORCH_CHECK(false, "Not valid vec_load_size.");
    }
    C10_CUDA_CHECK(cudaGetLastError());
  };

  int vec_load_size = (num_tiles_m - 1) % 4 + 1;
  if (vec_load_size == 3) vec_load_size = 1;
  int n_tiles_in_tb = TB_DIM * vec_load_size;
  dim3 num_blocks = dim3(DIVUP(num_tiles_k, TB_DIM), DIVUP(num_tiles_m, vec_load_size));
  int slm_size = n_tiles_in_tb * SF_TILE_DIM_M * SF_TILE_DIM_K * sizeof(int8_t);
  launch_unswizzle(vec_load_size, num_blocks, slm_size);

  return output;
}
"""


_MODULE = load_inline(
    name="unswizzle_col_scaling_cuda",
    cpp_sources="at::Tensor unswizzle_col_scaling(at::Tensor swizzled, int64_t M_arg, int64_t K_arg);",
    cuda_sources=CUDA_SOURCE,
    functions=["unswizzle_col_scaling"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


def optimized_impl(*, swizzled: torch.Tensor, M: int, K: int) -> torch.Tensor:
    """Unswizzle a column-wise MXFP8 scale_inv buffer into compact column-major order.

    Parameters
    ----------
    swizzled : Tensor [M * K], uint8
        Scaling factors in the GEMM interleaved 128x4-tile layout.
    M : int
        Padded row extent of the scaling-factor matrix (multiple of 128).
    K : int
        Padded column extent of the scaling-factor matrix (multiple of 4).

    Returns
    -------
    Tensor [M * K], uint8
        Compact column-major scaling factors, i.e. element (m, k) at index ``k * M + m``.
    """
    return _MODULE.unswizzle_col_scaling(swizzled.contiguous(), M, K)
