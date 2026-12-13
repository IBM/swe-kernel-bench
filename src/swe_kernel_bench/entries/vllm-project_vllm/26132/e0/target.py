# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""fp8_ds_mla MLA KV-cache write (concat_and_cache_ds_mla_kernel)."""

import os

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>

#define VLLM_SHFL_XOR_SYNC_WIDTH(var, lane_mask, width) \
  __shfl_xor_sync(uint32_t(-1), var, lane_mask, width)

namespace vllm {
namespace fp8 {

// half -> fp8
__inline__ __device__ uint8_t scaled_convert_e4m3(const uint16_t& a,
                                                  const float scale) {
  __half_raw h;
  h.x = a;
  __nv_fp8_storage_t res = __nv_cvt_float_to_fp8(
      __half2float(__half(h)) / scale, __NV_SATFINITE, __NV_E4M3);
  return (uint8_t)res;
}

// bf16 -> fp8
__inline__ __device__ uint8_t scaled_convert_e4m3(const __nv_bfloat16& a,
                                                  const float scale) {
  __nv_fp8_storage_t res = __nv_cvt_float_to_fp8(__bfloat162float(a) / scale,
                                                 __NV_SATFINITE, __NV_E4M3);
  return (uint8_t)res;
}

}  // namespace fp8

template <typename scalar_t, typename cache_t>
__global__ void concat_and_cache_ds_mla_kernel(
    const scalar_t* __restrict__ kv_c,  // [num_tokens, kv_lora_rank]
    const scalar_t* __restrict__ k_pe,  // [num_tokens, pe_dim]
    cache_t* __restrict__ kv_cache,  // [num_blocks, block_size, (kv_lora_rank
                                     // + pe_dim)]
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]
    const int block_stride,                    //
    const int entry_stride,                    //
    const int kv_c_stride,                     //
    const int k_pe_stride,                     //
    const int kv_lora_rank,                    //
    const int pe_dim,                          //
    const int block_size,                      //
    const float* scale                         //
) {
  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  // NOTE: slot_idx can be -1 if the token is padded
  if (slot_idx < 0) {
    return;
  }
  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;
  const int64_t dst_idx_start =
      block_idx * block_stride + block_offset * entry_stride;

  // For the NoPE part, each tile of 128 elements is handled by half of one warp
  // (16 threads). There are 4 total tiles, so 2 warps (64 threads).
  // Lanes 0 and 16 of each warp write the scale values for that warp's tiles.
  // The RoPE part (last 64 elements) is handled by another 1 warp (32 threads).
  // So in total, we use 3 warps (96 threads) per block.

  // Cast kv_cache to 16_bit for RoPE values
  scalar_t* kv_cache_16bit =
      reinterpret_cast<scalar_t*>(&kv_cache[dst_idx_start]);

  // The last warp handles the RoPE part
  if (threadIdx.x >= 64) {
    // Each thread handles two elements of RoPE
    const int8_t pe_idx_start = (threadIdx.x - 64) * 2;
    const int64_t src_idx = token_idx * k_pe_stride + pe_idx_start;
    // Vectorized load of two 16-bit values, performed as one 32-bit load
    const int32_t vals = *reinterpret_cast<const int32_t*>(&k_pe[src_idx]);
    // RoPE values start after the packed 8-bit NoPE values and the
    // 32-bit scales
    const int64_t dst_idx = kv_lora_rank / 2 + 8 + pe_idx_start;
    // Vectorized store of two 16-bit values, performed as one 32-bit store
    *reinterpret_cast<int32_t*>(&kv_cache_16bit[dst_idx]) = vals;
    return;
  }

  // The first two warps handle the NoPE part
  const int8_t warp_idx = threadIdx.x >> 5;
  const int8_t lane_idx = threadIdx.x & 31;
  const int8_t tile_idx = warp_idx * 2 + (lane_idx >> 4);

  // Each thread handles 8 elements of NoPE
  // Load the NoPE elements for this thread into registers
  const int64_t src_idx_start = token_idx * kv_c_stride + (threadIdx.x * 8);
  // Vectorized load of eight 16-bit values, performed as an int4 load
  const int4 vals_i4 = *reinterpret_cast<const int4*>(&kv_c[src_idx_start]);
  const scalar_t* vals = reinterpret_cast<const scalar_t*>(&vals_i4);

  // Max absolute value of this thread's elements
  float max_abs = fmaxf(fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])),
                              fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
                        fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])),
                              fmaxf(fabsf(vals[6]), fabsf(vals[7]))));

  // Warp-level reduction to find the max absolute value in each half-warp
#pragma unroll
  for (int offset = 8; offset > 0; offset /= 2) {
    max_abs = fmaxf(max_abs, VLLM_SHFL_XOR_SYNC_WIDTH(max_abs, offset, 16));
  }

  // Compute the scale for the tile
  float tile_scale = max_abs / 448.f;

  // The first lane of each half-warp writes the scale to kv_cache
  if ((lane_idx == 0) || (lane_idx == 16)) {
    float* kv_cache_32bit = reinterpret_cast<float*>(&kv_cache[dst_idx_start]);
    const uint64_t dst_idx = kv_lora_rank / 4 + tile_idx;
    kv_cache_32bit[dst_idx] = tile_scale;
  }

  // Now all threads in the block scale and write their elements
  // NoPE data is packed in the first kv_lora_rank/2 bytes (first 256 bytes)
  const int64_t dst_idx_base = dst_idx_start + (threadIdx.x * 8);

  uint8_t result[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    result[i] = fp8::scaled_convert_e4m3(vals[i], tile_scale);
  }

  // Store as aligned 64-bit writes
  *reinterpret_cast<uint64_t*>(&kv_cache[dst_idx_base]) =
      *reinterpret_cast<const uint64_t*>(result);
}

}  // namespace vllm

#define CALL_CONCAT_AND_CACHE_DS_MLA(KV_T, CACHE_T)                     \
  vllm::concat_and_cache_ds_mla_kernel<KV_T, CACHE_T>                   \
      <<<grid, block, 0, stream>>>(                                     \
          reinterpret_cast<KV_T*>(kv_c.data_ptr()),                     \
          reinterpret_cast<KV_T*>(k_pe.data_ptr()),                     \
          reinterpret_cast<CACHE_T*>(kv_cache.data_ptr()),              \
          slot_mapping.data_ptr<int64_t>(), block_stride, entry_stride, \
          kv_c_stride, k_pe_stride, kv_lora_rank, pe_dim, block_size,   \
          reinterpret_cast<const float*>(scale.data_ptr()));

void concat_and_cache_ds_mla(
    torch::Tensor& kv_c,          // [num_tokens, kv_lora_rank]
    torch::Tensor& k_pe,          // [num_tokens, pe_dim]
    torch::Tensor& kv_cache,      // [num_blocks, block_size, entry_size]
    torch::Tensor& slot_mapping,  // [num_tokens]
    torch::Tensor& scale) {
  int num_tokens = slot_mapping.size(0);
  int kv_lora_rank = kv_c.size(1);
  int pe_dim = k_pe.size(1);
  int block_size = kv_cache.size(1);

  TORCH_CHECK(kv_lora_rank == 512, "kv_lora_rank must be 512 for fp8_ds_mla");
  TORCH_CHECK(pe_dim == 64, "pe_dim must be 64 for fp8_ds_mla");
  TORCH_CHECK(kv_cache.size(2) == 656 / kv_cache.itemsize(),
              "kv_cache.size(2) must be 656 bytes for fp8_ds_mla");
  TORCH_CHECK(kv_c.itemsize() == 2, "kv_c.itemsize() must be 2 for fp8_ds_mla");
  TORCH_CHECK(k_pe.itemsize() == 2, "k_pe.itemsize() must be 2 for fp8_ds_mla");

  int kv_c_stride = kv_c.stride(0);
  int k_pe_stride = k_pe.stride(0);
  int block_stride = kv_cache.stride(0);
  int entry_stride = kv_cache.stride(1);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(kv_c));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  dim3 grid(num_tokens);
  // For the NoPE part, each tile of 128 elements is handled by half of one
  // warp (16 threads). There are 4 total tiles, so 2 warps (64 threads).
  // Lanes 0 and 16 of each warp write the scale values for that warp's tiles.
  // The RoPE part (last 64 elements) is handled by another 1 warp (32
  // threads). So in total, we use 3 warps (96 threads) per block.
  dim3 block(96);

  if (kv_c.scalar_type() == at::ScalarType::Half) {
    CALL_CONCAT_AND_CACHE_DS_MLA(uint16_t, uint8_t);
  } else if (kv_c.scalar_type() == at::ScalarType::BFloat16) {
    CALL_CONCAT_AND_CACHE_DS_MLA(__nv_bfloat16, uint8_t);
  } else {
    TORCH_CHECK(false, "Unsupported input type of kv cache");
  }
}
"""

_CPP_SRC = r"""
void concat_and_cache_ds_mla(torch::Tensor& kv_c, torch::Tensor& k_pe,
                             torch::Tensor& kv_cache,
                             torch::Tensor& slot_mapping, torch::Tensor& scale);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        build_dir = os.path.join(
            os.environ.get(
                "TORCH_EXTENSIONS_DIR",
                os.path.join(os.path.expanduser("~"), ".cache/torch_extensions"),
            ),
            "ds_mla_cache_tgt",
        )
        os.makedirs(build_dir, exist_ok=True)
        _MODULE = load_inline(
            name="ds_mla_cache_tgt",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["concat_and_cache_ds_mla"],
            extra_cuda_cflags=[
                "-O3",
                "--expt-relaxed-constexpr",
                # vLLM's own build removes these torch defaults for CUDA >= 12
                # (cmake/utils.cmake), which is what lets the kernel body use
                # implicit __nv_bfloat16 <-> float conversions.
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
            ],
            build_directory=build_dir,
            verbose=False,
        )
    return _MODULE


def optimized_impl(*, kv_c: torch.Tensor, k_pe: torch.Tensor,
                   kv_cache: torch.Tensor, slot_mapping: torch.Tensor,
                   scale: torch.Tensor) -> torch.Tensor:
    module = _get_module()
    module.concat_and_cache_ds_mla(kv_c, k_pe, kv_cache, slot_mapping, scale)
    return kv_cache
