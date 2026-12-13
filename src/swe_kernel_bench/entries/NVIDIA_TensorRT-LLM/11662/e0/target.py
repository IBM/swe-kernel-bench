# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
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

"""FP8 e4m3 per-tensor quantization of a bf16 matrix."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <type_traits>

namespace
{

constexpr int CTA_SIZE = 256;
constexpr int kVecSize = 8;
constexpr int kPairsPerVec = kVecSize / 2;
constexpr int64_t kMaxGridDim = 65536;

enum class QuantizeMode
{
    PER_TOKEN,
    PER_CHANNEL,
    PER_TENSOR,
};

inline int64_t scaleMatrixVecGridSize(int64_t numel)
{
    int64_t vecElements = numel / kVecSize;
    int64_t blocks = (vecElements + CTA_SIZE - 1) / CTA_SIZE;
    return std::max(int64_t(1), std::min(blocks, kMaxGridDim));
}

template <bool QUANTIZE>
__inline__ __device__ float scale(float a, float b)
{
    return QUANTIZE ? a / b : a * b;
}

// Vectorized PER_TENSOR kernel for bf16 input -> fp8 output.
// Each thread processes 8 bf16 values per iteration via 128-bit loads / 64-bit stores.
// T_S may be float or __nv_bfloat16; the single scale element is converted to float once.
template <bool QUANTIZE, typename T_S>
__global__ void scaleMatrixPerTensorVec(
    __nv_fp8_e4m3* output, T_S const* input_scale, __nv_bfloat16 const* input, int64_t numel)
{
    float const s = static_cast<float>(input_scale[0]);
    float const factor = QUANTIZE ? (1.0f / s) : s;
    int64_t const vecElements = numel / kVecSize;
    int64_t const stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t vi = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x; vi < vecElements; vi += stride)
    {
        int64_t const base = vi * kVecSize;

        // 128-bit load: 8 x bf16
        float4 raw = *reinterpret_cast<float4 const*>(input + base);
        __nv_bfloat162 const* pairs = reinterpret_cast<__nv_bfloat162 const*>(&raw);

        // Convert 4 x bf16-pair -> 4 x float2 -> 4 x fp8-pair -> pack into 2 x uint32
        __nv_fp8x2_storage_t fp8_pairs[kPairsPerVec];
#pragma unroll
        for (int p = 0; p < kPairsPerVec; ++p)
        {
            float2 f2 = __bfloat1622float2(pairs[p]);
            f2.x *= factor;
            f2.y *= factor;
            fp8_pairs[p] = __nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3);
        }

        // 64-bit store: 8 x fp8
        *reinterpret_cast<uint2*>(output + base) = *reinterpret_cast<uint2 const*>(fp8_pairs);
    }

    // Scalar tail for remaining elements (numel not divisible by 8)
    int64_t const tailStart = vecElements * kVecSize;
    for (int64_t i = tailStart + threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x; i < numel; i += stride)
    {
        output[i] = __nv_fp8_e4m3(static_cast<float>(input[i]) * factor);
    }
}

template <QuantizeMode QUANTIZE_MODE, bool QUANTIZE, typename T_OUT, typename T_S, typename T_IN>
__global__ void scaleMatrix(T_OUT* output, T_S const* input_scale, T_IN const* input, int64_t numel, int64_t lda)
{
    for (int64_t i = threadIdx.x + blockIdx.x * blockDim.x; i < numel; i += blockDim.x * gridDim.x)
    {

        if (QUANTIZE_MODE == QuantizeMode::PER_CHANNEL)
        {
            output[i] = T_OUT(scale<QUANTIZE>(static_cast<float>(input[i]), static_cast<float>(input_scale[i % lda])));
        }
        else if (QUANTIZE_MODE == QuantizeMode::PER_TOKEN)
        {
            output[i] = T_OUT(scale<QUANTIZE>(static_cast<float>(input[i]), static_cast<float>(input_scale[i / lda])));
        }
        else if (QUANTIZE_MODE == QuantizeMode::PER_TENSOR)
        {
            output[i] = T_OUT(scale<QUANTIZE>(static_cast<float>(input[i]), static_cast<float>(input_scale[0])));
        }
    }
}

// Helper: can we use the vectorized PER_TENSOR kernel for this type combination?
template <typename T_OUT, typename T_S, typename T_IN>
struct CanUseVecPerTensor : std::false_type
{
};

template <>
struct CanUseVecPerTensor<__nv_fp8_e4m3, float, __nv_bfloat16> : std::true_type
{
};

template <>
struct CanUseVecPerTensor<__nv_fp8_e4m3, __nv_bfloat16, __nv_bfloat16> : std::true_type
{
};

template <typename T_OUT, typename T_S, typename T_IN>
void invokeQuantizeMatrix(T_OUT* output, T_S const* input_scale, T_IN const* input, int64_t numel, int64_t lda,
    QuantizeMode quantize_mode, cudaStream_t stream)
{
    // PER_TENSOR + bf16->fp8: use vectorized kernel (128-bit loads, supports float or bf16 scale)
    if constexpr (CanUseVecPerTensor<T_OUT, T_S, T_IN>::value)
    {
        // Alignment check
        constexpr std::uintptr_t kInputAlign = alignof(float4);
        constexpr std::uintptr_t kOutputAlign = alignof(uint2);
        bool const aligned = (reinterpret_cast<std::uintptr_t>(input) % kInputAlign == 0)
            && (reinterpret_cast<std::uintptr_t>(output) % kOutputAlign == 0);

        if (quantize_mode == QuantizeMode::PER_TENSOR && aligned)
        {
            dim3 grid(static_cast<unsigned int>(scaleMatrixVecGridSize(numel)));
            dim3 block(CTA_SIZE);
            cudaLaunchConfig_t config;
            config.gridDim = grid;
            config.blockDim = block;
            config.dynamicSmemBytes = 0;
            config.stream = stream;
            config.numAttrs = 0;
            config.attrs = nullptr;
            cudaLaunchKernelEx(&config, scaleMatrixPerTensorVec<true, T_S>, output, input_scale, input, numel);
            return;
        }
    }

    dim3 grid(1024);
    dim3 block(CTA_SIZE);
    cudaLaunchConfig_t config;
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    config.numAttrs = 0;
    config.attrs = nullptr;
    if (quantize_mode == QuantizeMode::PER_CHANNEL)
    {
        cudaLaunchKernelEx(&config, scaleMatrix<QuantizeMode::PER_CHANNEL, true, T_OUT, T_S, T_IN>, output, input_scale,
            input, numel, lda);
    }
    else if (quantize_mode == QuantizeMode::PER_TOKEN)
    {
        cudaLaunchKernelEx(&config, scaleMatrix<QuantizeMode::PER_TOKEN, true, T_OUT, T_S, T_IN>, output, input_scale,
            input, numel, lda);
    }
    else if (quantize_mode == QuantizeMode::PER_TENSOR)
    {
        cudaLaunchKernelEx(&config, scaleMatrix<QuantizeMode::PER_TENSOR, true, T_OUT, T_S, T_IN>, output, input_scale,
            input, numel, lda);
    }
}

} // namespace

at::Tensor quantize_e4m3_per_tensor(at::Tensor input, at::Tensor input_scale)
{
    at::Tensor quantized_input = torch::empty(
        input.sizes(), torch::dtype(torch::kFloat8_e4m3fn).device(torch::kCUDA).requires_grad(false));

    auto stream = c10::cuda::getCurrentCUDAStream();

    invokeQuantizeMatrix(reinterpret_cast<__nv_fp8_e4m3*>(quantized_input.data_ptr()),
        reinterpret_cast<float const*>(input_scale.data_ptr()),
        reinterpret_cast<__nv_bfloat16 const*>(input.data_ptr()), input.numel(), input.size(-1),
        QuantizeMode::PER_TENSOR, stream);

    return quantized_input;
}
"""

_CPP_SRC = r"""
#include <ATen/ATen.h>
at::Tensor quantize_e4m3_per_tensor(at::Tensor input, at::Tensor input_scale);
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = load_inline(
            name="fp8_per_tensor_quant_vec",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["quantize_e4m3_per_tensor"],
            extra_cuda_cflags=[
                "-O3",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                "-U__CUDA_NO_BFLOAT162_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF_OPERATORS__",
            ],
            verbose=False,
        )
    return _module


def optimized_impl(*, input, input_scale):
    return _get_module().quantize_e4m3_per_tensor(input.contiguous(), input_scale.float())
