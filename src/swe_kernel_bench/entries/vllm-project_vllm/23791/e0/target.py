# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace vllm {

template <typename scalar_t, typename cache_t>
__global__ void cp_fused_concat_and_cache_mla_kernel(
    const scalar_t* __restrict__ kv_c,  // [num_full_tokens, kv_lora_rank]
    const scalar_t* __restrict__ k_pe,  // [num_full_tokens, pe_dim]
    const int64_t* __restrict__ cp_local_token_select_indices,  // [num_tokens]
    cache_t* __restrict__ kv_cache,  // [num_blocks, block_size, (kv_lora_rank
                                     // + pe_dim)]
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]
    const int block_stride,                    //
    const int entry_stride,                    //
    const int kv_c_stride,                     //
    const int k_pe_stride,                     //
    const int kv_lora_rank,                    //
    const int pe_dim,                          //
    const int block_size                       //
) {
  const int64_t token_idx = cp_local_token_select_indices[blockIdx.x];
  const int64_t slot_idx = slot_mapping[blockIdx.x];
  // NOTE: slot_idx can be -1 if the token is padded
  if (slot_idx < 0) {
    return;
  }
  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;

  auto copy = [&](const scalar_t* __restrict__ src, cache_t* __restrict__ dst,
                  int src_stride, int dst_stride, int size, int offset) {
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
      const int64_t src_idx = token_idx * src_stride + i;
      const int64_t dst_idx =
          block_idx * block_stride + block_offset * entry_stride + i + offset;
      dst[dst_idx] = src[src_idx];
    }
  };

  copy(kv_c, kv_cache, kv_c_stride, block_stride, kv_lora_rank, 0);
  copy(k_pe, kv_cache, k_pe_stride, block_stride, pe_dim, kv_lora_rank);
}

}  // namespace vllm

#define CALL_CP_FUSED_CONCAT_AND_CACHE_MLA(KV_T, CACHE_T)               \
  vllm::cp_fused_concat_and_cache_mla_kernel<KV_T, CACHE_T>             \
      <<<grid, block, 0, stream>>>(                                     \
          reinterpret_cast<KV_T*>(kv_c.data_ptr()),                     \
          reinterpret_cast<KV_T*>(k_pe.data_ptr()),                     \
          cp_local_token_select_indices.data_ptr<int64_t>(),            \
          reinterpret_cast<CACHE_T*>(kv_cache.data_ptr()),              \
          slot_mapping.data_ptr<int64_t>(), block_stride, entry_stride, \
          kv_c_stride, k_pe_stride, kv_lora_rank, pe_dim, block_size);

// Note(hc): cp_fused_concat_and_cache_mla fuses the following three kernel
// calls into one:
// k_c_normed.index_select(0, cp_local_token_select_indices) + \
// k_pe.squeeze(1).index_select(0, cp_local_token_select_indices) + \
// concat_and_cache_mla.
void cp_fused_concat_and_cache_mla(
    torch::Tensor& kv_c,  // [num_total_tokens, kv_lora_rank]
    torch::Tensor& k_pe,  // [num_total_tokens, pe_dim]
    torch::Tensor& cp_local_token_select_indices,  // [num_tokens]
    torch::Tensor& kv_cache,     // [num_blocks, block_size, (kv_lora_rank +
                                 // pe_dim)]
    torch::Tensor& slot_mapping  // [num_tokens] or [num_actual_tokens]
) {
  int num_tokens = slot_mapping.size(0);
  int kv_lora_rank = kv_c.size(1);
  int pe_dim = k_pe.size(1);
  int block_size = kv_cache.size(1);

  TORCH_CHECK(kv_cache.size(2) == kv_lora_rank + pe_dim);

  int kv_c_stride = kv_c.stride(0);
  int k_pe_stride = k_pe.stride(0);
  int block_stride = kv_cache.stride(0);
  int entry_stride = kv_cache.stride(1);

  dim3 grid(num_tokens);
  dim3 block(std::min(kv_lora_rank, 512));
  const at::cuda::OptionalCUDAGuard device_guard(device_of(kv_c));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  if (kv_c.scalar_type() == at::ScalarType::Float) {
    CALL_CP_FUSED_CONCAT_AND_CACHE_MLA(float, float);
  } else if (kv_c.scalar_type() == at::ScalarType::Half) {
    CALL_CP_FUSED_CONCAT_AND_CACHE_MLA(uint16_t, uint16_t);
  } else if (kv_c.scalar_type() == at::ScalarType::BFloat16) {
    CALL_CP_FUSED_CONCAT_AND_CACHE_MLA(__nv_bfloat16, __nv_bfloat16);
  } else {
    TORCH_CHECK(false,
                "Unsupported dtype for cp_fused_concat_and_cache_mla");
  }
}
"""

_CPP_SRC = r"""
void cp_fused_concat_and_cache_mla(
    torch::Tensor& kv_c, torch::Tensor& k_pe,
    torch::Tensor& cp_local_token_select_indices, torch::Tensor& kv_cache,
    torch::Tensor& slot_mapping);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="cache_kernels_cp_fused_concat_and_cache_mla",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["cp_fused_concat_and_cache_mla"],
            extra_cuda_cflags=["-O3"],
        )
    return _MODULE


def optimized_impl(*, kv_c, k_pe, cp_local_token_select_indices, kv_cache,
                   slot_mapping):
    mod = _get_module()
    mod.cp_fused_concat_and_cache_mla(kv_c, k_pe,
                                      cp_local_token_select_indices, kv_cache,
                                      slot_mapping)
    return kv_cache
