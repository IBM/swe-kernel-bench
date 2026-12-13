# Upstream legal notices.
# Copyright (c) 2019-2023, NVIDIA CORPORATION.  All rights reserved.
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
# Copyright (c) 2020-2023, NVIDIA CORPORATION.  All rights reserved.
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

"""Unswizzled MXFP4 weight dequantization.

CUDA implementation: each thread handles one packed byte in a grid-stride loop,
splitting the low/high nibbles, looking each up in a 16-entry fp4 table and
scaling by the corresponding e8m0 block scale.
"""

import torch
from torch.utils.cpp_extension import load_inline


CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>

__global__ void mxfp4DequantizeUnswizzledKernel(float* output, uint8_t const* weight, uint8_t const* scale,
    int64_t numPacked, int64_t k, int64_t scaleStride, int64_t groupSize)
{
    // Keep the LUT identical to the CPU reference implementation.
    float const fp4Lut[16]
        = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, 0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    auto const* scaleE8m0 = reinterpret_cast<__nv_fp8_e8m0 const*>(scale);

    for (int64_t packedIdx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; packedIdx < numPacked;
         packedIdx += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        uint8_t const packed = weight[packedIdx];
        uint8_t const low = packed & 0xF;
        uint8_t const high = (packed & 0xF0) >> 4;

        int64_t const scaleNIdx = packedIdx / (k / 2);
        int64_t const scaleKIdx = ((packedIdx * 2) % k) / groupSize;
        // static_cast<float>(__nv_fp8_e8m0) decodes the e8m0 scale, matching the CPU reference exactly.
        float const scaleValue = static_cast<float>(scaleE8m0[scaleNIdx * scaleStride + scaleKIdx]);

        output[2 * packedIdx] = fp4Lut[low] * scaleValue;
        output[2 * packedIdx + 1] = fp4Lut[high] * scaleValue;
    }
}

void invokeMxfp4DequantizeUnswizzled(float* output, uint8_t const* weight, uint8_t const* scale, int64_t numPacked,
    int64_t k, int64_t scaleStride, int64_t groupSize, cudaStream_t stream)
{
    if (numPacked <= 0)
    {
        return;
    }
    constexpr int block = 256;
    int64_t const numBlocks = (numPacked + block - 1) / block;
    dim3 const grid(static_cast<unsigned int>(std::min<int64_t>(numBlocks, 65535)));
    mxfp4DequantizeUnswizzledKernel<<<grid, block, 0, stream>>>(
        output, weight, scale, numPacked, k, scaleStride, groupSize);
}

#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

at::Tensor mxfp4_dequantize_unswizzled(at::Tensor weight, at::Tensor scale, int64_t group_size)
{
    // weight (n, k / 2)
    // scale (n, k / group_size)

    CHECK_CONTIGUOUS(weight);
    CHECK_CONTIGUOUS(scale);
    TORCH_CHECK(weight.numel() != 0, "weight should not be empty tensor");
    TORCH_CHECK(weight.dtype() == torch::kUInt8, "Weight must be a packed int8 tensor");
    TORCH_CHECK(scale.dtype() == torch::kUInt8, "Scale must be a int8 tensor");

    TORCH_CHECK(weight.size(0) == scale.size(0))
    TORCH_CHECK(weight.size(1) * 2 == scale.size(1) * group_size)

    int const n = weight.size(0);
    int const k = weight.size(1) * 2;

    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(scale.is_cuda(), "scale must be a CUDA tensor when weight is on CUDA");
    TORCH_CHECK(weight.device() == scale.device(), "weight and scale must be on the same device");
    at::cuda::CUDAGuard const device_guard(weight.device());
    at::Tensor dequant_weight
        = torch::empty({n, k}, torch::dtype(torch::kFloat).device(weight.device()).requires_grad(false));
    auto stream = c10::cuda::getCurrentCUDAStream(weight.device().index());
    invokeMxfp4DequantizeUnswizzled(dequant_weight.data_ptr<float>(), weight.data_ptr<uint8_t>(),
        scale.data_ptr<uint8_t>(), weight.numel(), k, scale.size(1), group_size, stream);
    return dequant_weight;
}
"""


# Declaration for the pybind glue; the definition lives in the .cu above.
CPP_SOURCE = r"""
#include <torch/extension.h>
at::Tensor mxfp4_dequantize_unswizzled(at::Tensor weight, at::Tensor scale, int64_t group_size);
"""


_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="mxfp4_dequant_unswizzled_cuda",
            cpp_sources=CPP_SOURCE,
            cuda_sources=CUDA_SOURCE,
            functions=["mxfp4_dequantize_unswizzled"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _MODULE


def optimized_impl(*, weight: torch.Tensor, scale: torch.Tensor, group_size: int) -> torch.Tensor:
    """Dequantize a packed MXFP4 weight (n, k/2) into (n, k) float32."""
    return _get_module().mxfp4_dequantize_unswizzled(
        weight.contiguous(), scale.contiguous(), group_size
    )
