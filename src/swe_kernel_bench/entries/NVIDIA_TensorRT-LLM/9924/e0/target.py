# Upstream legal notices.
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Fused helix post-processing CUDA kernel for the cp_dim=2 layout.

One block per (token, head): warp 0 computes the log-sum-exp correction weights
for all cp ranks with a warp-level reduction into shared memory, while the
remaining warps run a NUM_PRE_LOAD-deep software-pipelined, 16-byte-vectorized
weighted accumulation over the cp dimension.
"""

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace
{
static constexpr int WARP_SIZE = 32;

// Utility: warp-level corrected sum
template <int N>
__device__ inline void warpReduceCorrectedSum(float (&correctedVal)[N], float (&maxVal)[N], float (&sumVal)[N])
{
    float warp_max = maxVal[0];
#pragma unroll
    for (int nn = 1; nn < N; ++nn)
        warp_max = fmaxf(warp_max, maxVal[nn]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL))
    asm("redux.sync.max.f32 %0, %1, 0xffffffff;\n" : "=f"(warp_max) : "f"(warp_max));
#else
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset *= 2)
        warp_max = fmaxf(warp_max, __shfl_xor_sync(0xffffffff, warp_max, offset));
#endif
    float global_sum = 0.F;
    float corrected_max_exp[N];
#pragma unroll
    for (int nn = 0; nn < N; ++nn)
    {
        corrected_max_exp[nn] = sumVal[nn] * expf(maxVal[nn] - warp_max);
        global_sum += corrected_max_exp[nn];
    }
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset *= 2)
        global_sum += __shfl_xor_sync(0xffffffff, global_sum, offset);
    auto norm = 1.F / global_sum;
#pragma unroll
    for (int nn = 0; nn < N; ++nn)
        correctedVal[nn] = corrected_max_exp[nn] * norm;
}

static constexpr int MAX_CP_VAL_PER_THREAD = 8;
static constexpr int MAX_CP = WARP_SIZE * MAX_CP_VAL_PER_THREAD;
static constexpr int BYTES_O_PER_THREAD = 16;
static constexpr int NUM_PRE_LOAD = 8;

static constexpr int MAX_THREADS = 256;
static constexpr int MAX_KV_LORA_BYTES = (MAX_THREADS - WARP_SIZE) * BYTES_O_PER_THREAD;

// Kernel: fused helix post-processing
// output: [num_tokens, num_heads * kv_lora_rank] (half)
// gathered_o: [num_tokens, num_heads, cp_size, kv_lora_rank] (half)
// gathered_stats: [num_tokens, num_heads, cp_size, 2] (fp32)
// note: we explicitly avoid using restrict here, to avoid getting ld.global.nc
// which may have longer latency
template <typename T>
__global__ void __launch_bounds__(MAX_THREADS) helix_postprocess_kernel_native(
    T* output, T const* gathered_o, float2 const* gathered_stats, int cp_size, int kv_lora_rank)
{
    // Each block processes one (token, head)
    // gridDim.x: num_tokens, gridDim.y: num_heads
    // there are two separate types of warps:
    // warp 0 calculates the correction values (one per cp_size)
    // all other warps pre-load the gathered_o elements for the current token/head
    // and once warp 0 is done, all other warps can start accumulating the output
    static constexpr int NUM_O_PER_THREAD = BYTES_O_PER_THREAD / sizeof(T);

    int tok_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int num_tokens = gridDim.x;
    int num_heads = gridDim.y;

    int const cp_size_aligned = ((cp_size + NUM_PRE_LOAD - 1) / NUM_PRE_LOAD) * NUM_PRE_LOAD;
    __shared__ float smem_correction[MAX_CP];

    int lane_idx = threadIdx.x % WARP_SIZE;
    int warp_idx = __shfl_sync(0xffffffff, threadIdx.x / WARP_SIZE, 0);

    // all warps except first pre-load the gathered_o elements for the current
    // token/head
    T const* gathered_o_off;
    gathered_o_off = gathered_o + tok_idx * num_heads * cp_size * kv_lora_rank + head_idx * cp_size * kv_lora_rank;
    // we subtract WARP_SIZE because first warp is not participating in pre-load
    gathered_o_off += (threadIdx.x - WARP_SIZE) * NUM_O_PER_THREAD;
    float4 const* gathered_o_16b = reinterpret_cast<float4 const*>(gathered_o_off);
    int gathered_16b_stride = (kv_lora_rank) / NUM_O_PER_THREAD;
    int stats_offset = tok_idx * num_heads * cp_size + head_idx * cp_size;
    int stats_stride = 1;

    float max_values[MAX_CP_VAL_PER_THREAD];
    float sum_values[MAX_CP_VAL_PER_THREAD];
    T vals[NUM_PRE_LOAD][NUM_O_PER_THREAD];
    float final_sum[NUM_O_PER_THREAD];
    float corr_vals[NUM_PRE_LOAD];
    T output_typed[NUM_O_PER_THREAD];

    if (warp_idx == 0)
    {
        // the warp collectively calculates the correction values
#pragma unroll
        for (int cp_val_idx = 0; cp_val_idx < MAX_CP_VAL_PER_THREAD; ++cp_val_idx)
        {
            auto cp_idx = cp_val_idx * WARP_SIZE + lane_idx;
            auto stats_idx = stats_offset + cp_idx * stats_stride;
            float2 stats = cp_idx < cp_size ? gathered_stats[stats_idx] : make_float2(-INFINITY, 0.F);
            max_values[cp_val_idx] = stats.x;
            sum_values[cp_val_idx] = stats.y;
        }
        float corrected_values[MAX_CP_VAL_PER_THREAD];
        warpReduceCorrectedSum(corrected_values, max_values, sum_values);
#pragma unroll
        for (int cp_val_idx = 0; cp_val_idx < MAX_CP_VAL_PER_THREAD; ++cp_val_idx)
        {
            auto cp_idx = cp_val_idx * WARP_SIZE + lane_idx;
            smem_correction[cp_idx] = corrected_values[cp_val_idx];
        }
    }
    else
    {
        // all other warps pre-load the gathered_o elements
#pragma unroll
        for (int cp_idx = 0; cp_idx < NUM_PRE_LOAD && cp_idx < cp_size; ++cp_idx)
        {
            auto val = gathered_o_16b[cp_idx * gathered_16b_stride];
            *reinterpret_cast<float4*>(vals[cp_idx]) = val;
        }
#pragma unroll
        for (int o_idx = 0; o_idx < NUM_O_PER_THREAD; ++o_idx)
        {
            final_sum[o_idx] = 0.F;
        }
    }
    __syncthreads();

    // warp 0 exits early
    if (warp_idx == 0)
        return;

#pragma unroll
    for (int cp_idx = 0; cp_idx < NUM_PRE_LOAD && cp_idx < cp_size; ++cp_idx)
    {
        corr_vals[cp_idx] = smem_correction[cp_idx];
    }

    for (int cp_idx_base = NUM_PRE_LOAD; cp_idx_base < cp_size_aligned; cp_idx_base += NUM_PRE_LOAD)
    {
#pragma unroll
        for (int cp_idx = 0; cp_idx < NUM_PRE_LOAD; ++cp_idx)
        {
#pragma unroll
            for (int o_idx = 0; o_idx < NUM_O_PER_THREAD; ++o_idx)
            {
                final_sum[o_idx] += static_cast<float>(vals[cp_idx][o_idx]) * corr_vals[cp_idx];
            }
        }
#pragma unroll
        for (int cp_idx = 0; cp_idx < NUM_PRE_LOAD; ++cp_idx)
        {
            *reinterpret_cast<float4*>(vals[cp_idx]) = cp_idx_base + cp_idx < cp_size
                ? gathered_o_16b[(cp_idx_base + cp_idx) * gathered_16b_stride]
                : make_float4(0.F, 0.F, 0.F, 0.F);
            corr_vals[cp_idx] = cp_idx_base + cp_idx < cp_size ? smem_correction[cp_idx_base + cp_idx] : 0.F;
        }
    }
#pragma unroll
    for (int cp_idx = 0; cp_idx < NUM_PRE_LOAD && cp_idx < cp_size; ++cp_idx)
    {
#pragma unroll
        for (int o_idx = 0; o_idx < NUM_O_PER_THREAD; ++o_idx)
        {
            final_sum[o_idx] += static_cast<float>(vals[cp_idx][o_idx]) * corr_vals[cp_idx];
        }
    }
#pragma unroll
    for (int o_idx = 0; o_idx < NUM_O_PER_THREAD; ++o_idx)
    {
        output_typed[o_idx] = static_cast<T>(final_sum[o_idx]);
    }
    auto* output_off = output + tok_idx * num_heads * kv_lora_rank + head_idx * kv_lora_rank;
    output_off += (threadIdx.x - WARP_SIZE) * NUM_O_PER_THREAD;
    *reinterpret_cast<float4*>(output_off) = *reinterpret_cast<float4*>(output_typed);
}

template <typename T>
struct HelixPostProcParams
{
    T* output;
    T const* gathered_o;
    float2 const* gathered_stats;
    int cp_size;
    int num_tokens;
    int num_heads;
    int kv_lora_rank;
};

template <typename T>
void helixPostProcessNative(HelixPostProcParams<T> const& params, cudaStream_t stream)
{
    // Check that gathered_o is 16-byte aligned
    TORCH_CHECK(reinterpret_cast<uintptr_t>(params.gathered_o) % 16 == 0,
        "gathered_o must be 16-byte aligned for async memcpy");
    TORCH_CHECK((params.kv_lora_rank * sizeof(T)) <= MAX_KV_LORA_BYTES,
        "kv_lora_rank * sizeof(T) must be <= MAX_KV_LORA_BYTES");
    // Check that kv_lora_rank * sizeof(T) is a multiple of 16
    TORCH_CHECK((params.kv_lora_rank * sizeof(T)) % 16 == 0,
        "kv_lora_rank * sizeof(T) must be a multiple of 16 for async memcpy");
    // Check that cp_size is not larger than the max fallback CP size
    TORCH_CHECK(params.cp_size <= MAX_CP, "cp_size > fallback max CP size");

    auto kernel_instance = helix_postprocess_kernel_native<T>;
    cudaLaunchConfig_t config;
    config.gridDim = dim3(params.num_tokens, params.num_heads);
    config.blockDim = WARP_SIZE + params.kv_lora_rank * sizeof(T) / 16;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    config.numAttrs = 0;
    config.attrs = nullptr;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel_instance, params.output, params.gathered_o,
        params.gathered_stats, params.cp_size, params.kv_lora_rank));
}

} // anonymous namespace

template <typename T>
inline at::Tensor helix_post_process_native_impl(
    at::Tensor const& gathered_o, at::Tensor const& gathered_stats, double scale, int cp_dim)
{
    TORCH_CHECK(gathered_o.is_cuda(), "gathered_o must be a CUDA tensor");
    TORCH_CHECK(gathered_o.is_contiguous(), "gathered_o must be contiguous");
    TORCH_CHECK(gathered_stats.is_cuda(), "gathered_stats must be a CUDA tensor");
    TORCH_CHECK(gathered_stats.is_contiguous(), "gathered_stats must be contiguous");

    // Only cp_dim=2 is supported
    TORCH_CHECK(cp_dim == 2,
        "cp_dim must be 2. Expects tensor shapes to be: \n"
        "gathered_o: [num_tokens, num_heads, cp_size, kv_lora_rank], \n"
        "gathered_stats: [num_tokens, num_heads, cp_size, 2]");

    // For cp_dim=2: tokens_dim=0, heads_dim=1
    auto tokens_dim = 0;
    auto heads_dim = 1;

    TORCH_CHECK(gathered_o.dim() == 4, "gathered_o must be 4D tensor [num_tokens, num_heads, cp_size, kv_lora_rank]");
    TORCH_CHECK(gathered_stats.dim() == 4, "gathered_stats must be 4D tensor [num_tokens, num_heads, cp_size, 2]");

    auto const num_tokens = gathered_stats.sizes()[tokens_dim];
    auto const num_heads = gathered_stats.sizes()[heads_dim];
    auto const cp_size = gathered_stats.sizes()[2];
    auto const kv_lora_rank = gathered_o.sizes()[3];

    // check remaining input tensor dimensions
    TORCH_CHECK(gathered_o.sizes()[2] == cp_size, "gathered_o cp_size dim must match");
    TORCH_CHECK(gathered_o.sizes()[tokens_dim] == num_tokens, "gathered_o tokens_dim must match num_tokens");
    TORCH_CHECK(gathered_o.sizes()[heads_dim] == num_heads, "gathered_o heads_dim must match num_heads");

    TORCH_CHECK(gathered_stats.sizes()[3] == 2, "gathered_stats last dimension must be 2");

    // Check data types
    TORCH_CHECK(
        gathered_o.scalar_type() == at::ScalarType::Half || gathered_o.scalar_type() == at::ScalarType::BFloat16,
        "gathered_o must be half or bfloat16");
    TORCH_CHECK(gathered_stats.scalar_type() == at::ScalarType::Float, "gathered_stats must be float32");

    // Check alignment requirements for gathered_o (16-byte aligned for async
    // memcpy)
    TORCH_CHECK(reinterpret_cast<uintptr_t>(gathered_o.data_ptr()) % 16 == 0, "gathered_o must be 16-byte aligned");

    // Check that kv_lora_rank * sizeof(data_type) is a multiple of 16
    size_t data_type_size = torch::elementSize(gathered_o.scalar_type());
    TORCH_CHECK((kv_lora_rank * data_type_size) % 16 == 0, "kv_lora_rank * sizeof(data_type) must be a multiple of 16");

    at::cuda::CUDAGuard const device_guard(gathered_o.device());

    // Create output tensor
    std::vector<int64_t> output_shape = {num_tokens, num_heads * kv_lora_rank};
    at::Tensor output = torch::empty(output_shape, gathered_o.options());

    // Get CUDA stream
    auto stream = c10::cuda::getCurrentCUDAStream(gathered_o.device().index());

    HelixPostProcParams<T> params{reinterpret_cast<T*>(output.mutable_data_ptr()),
        reinterpret_cast<T const*>(gathered_o.data_ptr()), reinterpret_cast<float2 const*>(gathered_stats.data_ptr()),
        static_cast<int>(cp_size), static_cast<int>(num_tokens), static_cast<int>(num_heads),
        static_cast<int>(kv_lora_rank)};
    helixPostProcessNative<T>(params, stream);

    if (scale != 1.0)
    {
        output *= scale;
    }

    return output;
}

at::Tensor helix_post_process_native(
    at::Tensor const& gathered_o, at::Tensor const& gathered_stats, double scale, int64_t cp_dim)
{
    TORCH_CHECK(cp_dim == 2, "cp_dim must be 2. Only cp_dim=2 layout is supported.");
    if (gathered_o.scalar_type() == at::ScalarType::Half)
    {
        return helix_post_process_native_impl<__half>(gathered_o, gathered_stats, scale, int(cp_dim));
    }
    else if (gathered_o.scalar_type() == at::ScalarType::BFloat16)
    {
        return helix_post_process_native_impl<__nv_bfloat16>(gathered_o, gathered_stats, scale, int(cp_dim));
    }
    else
    {
        TORCH_CHECK(false, "helix_post_process_native only supports half and bfloat16 tensors.");
    }
}
"""

CPP_SOURCE = r"""
#include <torch/extension.h>
at::Tensor helix_post_process_native(
    at::Tensor const& gathered_o, at::Tensor const& gathered_stats, double scale, int64_t cp_dim);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="helix_post_process_native_cuda",
            cpp_sources=CPP_SOURCE,
            cuda_sources=CUDA_SOURCE,
            functions=["helix_post_process_native"],
            extra_cflags=["-O3"],
            # load_inline injects -D__CUDA_NO_{HALF,BFLOAT16}_CONVERSIONS__, which
            # TensorRT-LLM's own build does not; undo them so the kernel's
            # static_cast<float>(__half) / static_cast<T>(float) compile as written.
            extra_cuda_cflags=[
                "-O3",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            ],
            verbose=False,
        )
    return _MODULE


def optimized_impl(
    *,
    gathered_o: torch.Tensor,
    gathered_stats: torch.Tensor,
    scale: float,
    cp_dim: int = 2,
) -> torch.Tensor:
    """Combine per-cp-rank attention partials using their log-sum-exp stats.

    Args:
        gathered_o: [num_tokens, num_heads, cp_size, kv_lora_rank], half/bfloat16
        gathered_stats: [num_tokens, num_heads, cp_size, 2], float32
        scale: output scale factor
        cp_dim: dimension holding the cp ranks (2)

    Returns:
        [num_tokens, num_heads * kv_lora_rank] with gathered_o's dtype.
    """
    return _get_module().helix_post_process_native(
        gathered_o, gathered_stats, float(scale), int(cp_dim)
    )
