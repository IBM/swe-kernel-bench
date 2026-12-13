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

"""Unpack a packed int4 tensor (two signed 4-bit values per byte) into int8."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA = r"""
#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>

__global__ void unpackInt4PackedTensorToInt8Kernel(int8_t* output, int8_t const* input, int64_t numPacked)
{
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < numPacked;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int8_t const packed = input[idx];
        // The double shift sign-extends the low nibble; the high nibble uses an arithmetic shift.
        int8_t const elt0 = static_cast<int8_t>(packed << 4) >> 4;
        int8_t const elt1 = static_cast<int8_t>(packed >> 4);
        output[2 * idx] = elt0;
        output[2 * idx + 1] = elt1;
    }
}

void invokeUnpackInt4PackedTensorToInt8(int8_t* output, int8_t const* input, int64_t numPacked, cudaStream_t stream)
{
    if (numPacked <= 0)
    {
        return;
    }
    constexpr int block = 256;
    int64_t const numBlocks = (numPacked + block - 1) / block;
    dim3 const grid(static_cast<unsigned int>(std::min<int64_t>(numBlocks, 65535)));
    unpackInt4PackedTensorToInt8Kernel<<<grid, block, 0, stream>>>(output, input, numPacked);
}
"""

_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <vector>

#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

void invokeUnpackInt4PackedTensorToInt8(int8_t* output, int8_t const* input, int64_t numPacked, cudaStream_t stream);

template <typename T>
inline T* get_ptr(torch::Tensor const& t)
{
    return reinterpret_cast<T*>(t.data_ptr());
}

torch::Tensor unpack_int4_packed_tensor_to_int8(torch::Tensor weight)
{
    CHECK_CONTIGUOUS(weight);
    TORCH_CHECK(weight.numel() != 0, "weight should not be empty tensor");
    TORCH_CHECK(weight.dtype() == torch::kInt8, "Weight must be a packed int8 tensor");

    std::vector<int64_t> int8_tensor_size(weight.dim());
    for (int i = 0; i < weight.dim(); ++i)
    {
        int8_tensor_size[i] = weight.size(i);
    }
    int8_tensor_size[weight.dim() - 1] *= 2;

    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    c10::cuda::CUDAGuard const device_guard(weight.device());
    torch::Tensor unpacked_weight
        = torch::empty(int8_tensor_size, torch::dtype(torch::kInt8).device(weight.device()).requires_grad(false));
    auto stream = c10::cuda::getCurrentCUDAStream(weight.device().index());
    invokeUnpackInt4PackedTensorToInt8(
        get_ptr<int8_t>(unpacked_weight), get_ptr<int8_t>(weight), weight.numel(), stream);
    return unpacked_weight;
}
"""

_MOD = load_inline(
    name="weight_only_quant_op_cuda",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["unpack_int4_packed_tensor_to_int8"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def optimized_impl(*, weight):
    return _MOD.unpack_int4_packed_tensor_to_int8(weight)
