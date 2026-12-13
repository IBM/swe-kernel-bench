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
#include <cfloat>  // FLT_MIN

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

  // Create 4 tile scales in shared memory
  __shared__ float smem[20];
  float* shard_abs_max = smem;
  float* tile_scales = smem + 16;

  // For the NoPE part, each tile of 128 elements is handled by 4 warps
  // (128 threads). There are 4 total tiles, so 16 warps (512 threads).
  // The first thread of the first warp in each tile writes the scale
  // value for the tile. The RoPE part (last 64 elements) is handled
  // by another 2 warps (64 threads).
  // So in total, we use 18 warps (576 threads) per block.

  // Cast kv_cache to 16_bit for RoPE values
  scalar_t* kv_cache_16bit =
      reinterpret_cast<scalar_t*>(&kv_cache[dst_idx_start]);

  // The last 64 threads handle the RoPE part
  if (threadIdx.x >= kv_lora_rank) {
    const int8_t pe_idx = threadIdx.x - kv_lora_rank;
    const int64_t src_idx = token_idx * k_pe_stride + pe_idx;
    // RoPE values start after the packed 8-bit NoPE values and the
    // 32-bit scales
    const int64_t dst_idx = kv_lora_rank / 2 + 8 + pe_idx;
    kv_cache_16bit[dst_idx] = k_pe[src_idx];
    return;
  }

  // Determine the scale for each chunk of NoPE
  const int16_t tile_idx = threadIdx.x >> 7;
  const int16_t warp_idx = (threadIdx.x & 127) >> 5;
  const int16_t lane_idx = threadIdx.x & 31;

  // Load the NoPE element for this thread into registers
  const int64_t src_idx = token_idx * kv_c_stride + threadIdx.x;
  const scalar_t src_val = kv_c[src_idx];

  // Warp-level reduction to find the max absolute value in the warp
  float max_abs = fabsf(src_val);
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    max_abs = fmaxf(max_abs, __shfl_down_sync(0xFFFFFFFF, max_abs, offset));
  }

  // The first lane of each warp in each tile writes the max_abs of this part
  // of the tile to shared memory
  if (lane_idx == 0) {
    shard_abs_max[tile_idx * 4 + warp_idx] = max_abs;
  }
  __syncthreads();

  // The first lane of the first warp in each tile computes the scale for the
  // tile and writes it to shared memory and to kv_cache
  if (warp_idx == 0 && lane_idx == 0) {
    float4 shard_abs_max_vec =
        reinterpret_cast<float4*>(shard_abs_max)[tile_idx];
    float tile_scale = fmaxf(fmaxf(shard_abs_max_vec.x, shard_abs_max_vec.y),
                             fmaxf(shard_abs_max_vec.z, shard_abs_max_vec.w)) /
                       448.f;

    // Avoid division by zero in `scaled_convert`
    tile_scales[tile_idx] = fmaxf(tile_scale, FLT_MIN);
    float* kv_cache_32bit = reinterpret_cast<float*>(&kv_cache[dst_idx_start]);
    const uint64_t dst_idx = kv_lora_rank / 4 + tile_idx;
    kv_cache_32bit[dst_idx] = tile_scales[tile_idx];
  }

  __syncthreads();

  // Now all threads in the block scale and write their element
  const float scale_val = tile_scales[tile_idx];
  const int64_t dst_idx = dst_idx_start + threadIdx.x;
  kv_cache[dst_idx] = fp8::scaled_convert_e4m3(src_val, scale_val);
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
  // For the NoPE part, each tile of 128 elements is handled by 4 warps
  // (128 threads). There are 4 total tiles, so 16 warps (512 threads).
  // The first thread of the first warp in each tile writes the scale
  // value for the tile. The RoPE part (last 64 elements) is handled
  // by another 2 warps (64 threads).
  // So in total, we use 18 warps (576 threads) per block.
  dim3 block(576);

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
            "ds_mla_cache_src",
        )
        os.makedirs(build_dir, exist_ok=True)
        _MODULE = load_inline(
            name="ds_mla_cache_src",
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


def source_impl(*, kv_c: torch.Tensor, k_pe: torch.Tensor,
                kv_cache: torch.Tensor, slot_mapping: torch.Tensor,
                scale: torch.Tensor) -> torch.Tensor:
    module = _get_module()
    module.concat_and_cache_ds_mla(kv_c, k_pe, kv_cache, slot_mapping, scale)
    return kv_cache
