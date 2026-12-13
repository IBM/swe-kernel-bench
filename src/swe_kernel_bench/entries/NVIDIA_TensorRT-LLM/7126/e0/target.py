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
# Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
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

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>

#define FINAL_MASK 0xffffffff

namespace
{

__device__ inline half2 cuda_abs(half2 val)
{
    return __habs2(val);
}

__device__ inline __nv_bfloat162 cuda_abs(__nv_bfloat162 val)
{
    return __habs2(val);
}

// Reduce a packed pair to the float max of its two lanes. Upstream this is
// `static_cast<float>(cuda_max(vec.x, vec.y))` (binary cuda_max on the scalar half type,
// then a conversion to float); expressed via the __hmax / __*2float intrinsics so it does
// not depend on the half/bfloat16 operator overloads that torch's build flags disable.
__device__ inline float maxToFloat(half2 val)
{
    return __half2float(__hmax(val.x, val.y));
}

__device__ inline float maxToFloat(__nv_bfloat162 val)
{
    return __bfloat162float(__hmax(val.x, val.y));
}

template <typename T>
__device__ inline T cuda_max(T val1, T val2)
{
    return (val1 > val2) ? val1 : val2;
}

__device__ inline half2 cuda_max(half2 val1, half2 val2)
{
    return __hmax2(val1, val2);
}

__device__ inline __nv_bfloat162 cuda_max(__nv_bfloat162 val1, __nv_bfloat162 val2)
{
    return __hmax2(val1, val2);
}

template <typename T, int NUM>
__inline__ __device__ T warpReduceMaxV2(T* val)
{
#pragma unroll
    for (int i = 0; i < NUM; i++)
    {
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            val[i] = max(val[i], __shfl_xor_sync(FINAL_MASK, val[i], mask, 32));
    }
    return (T) (0.0f);
}

template <typename T, int NUM>
__inline__ __device__ T blockReduceMaxV2(T* val)
{
    static __shared__ T shared[32][NUM];
    int lane = threadIdx.x & 0x1f; // in-warp idx
    int wid = threadIdx.x >> 5;    // warp idx

    warpReduceMaxV2<T, NUM>(val); // get maxx in each warp

    if (lane == 0)                // record in-warp maxx by warp Idx
    {
#pragma unroll
        for (int i = 0; i < NUM; i++)
        {
            shared[wid][i] = val[i];
        }
    }

    __syncthreads();

    // Modify from blockDim.x << 5 to blockDim.x / 32. to prevent
    // blockDim.x is not divided by 32
    bool is_mask = threadIdx.x < (blockDim.x / 32.f);
#pragma unroll
    for (int i = 0; i < NUM; i++)
    {
        val[i] = is_mask ? shared[lane][i] : (T) -1e20f;
    }
    warpReduceMaxV2<T, NUM>(val);

    return (T) 0.0f;
}

template <typename T>
struct VecTypeImpl
{
    using type = T;
};

template <>
struct VecTypeImpl<half>
{
    using type = half2;
};

template <>
struct VecTypeImpl<__nv_bfloat16>
{
    using type = __nv_bfloat162;
};

template <typename T>
using VecType = typename VecTypeImpl<T>::type;

template <typename T>
__device__ float getMaxAbs(float4& vec)
{
    auto absMaxVec = cuda_abs(reinterpret_cast<VecType<T>*>(&vec)[0]);
    for (int i = 1; i < 4; ++i)
    {
        absMaxVec = cuda_max(absMaxVec, cuda_abs(reinterpret_cast<VecType<T>*>(&vec)[i]));
    }
    float absMaxVal = maxToFloat(absMaxVec);
    blockReduceMaxV2<float, 1>(&absMaxVal);
    return absMaxVal;
}

template <typename T>
__global__ void computePerTokenGlobalScaleForFP4QuantizationKernel(
    int b, int m, int n, T const* input, int const* tokensPerBatch, float* globalScale)
{
    static constexpr int ElemsPerVec = 16 / sizeof(T);
    int batchIdx = blockIdx.x;
    int realTokensNum = (tokensPerBatch == nullptr) ? m : tokensPerBatch[batchIdx];
    input += batchIdx * m * n;
    globalScale += batchIdx * m;
    for (int tokenIdx = blockIdx.y; tokenIdx < realTokensNum; tokenIdx += gridDim.y)
    {
        float perTokenMaxAbsVal = 0.f;
        for (int vecIdx = threadIdx.x; vecIdx < n / ElemsPerVec; vecIdx += blockDim.x)
        {
            float4 vec = reinterpret_cast<float4 const*>(input + tokenIdx * n)[vecIdx];
            float maxAbsVal = getMaxAbs<T>(vec);
            perTokenMaxAbsVal = cuda_max(perTokenMaxAbsVal, maxAbsVal);
        }
        float globalScaleVal = 448.f * 6.f / perTokenMaxAbsVal;
        if (threadIdx.x == 0)
        {
            globalScale[tokenIdx] = globalScaleVal;
        }
    }
}

template <typename T>
void computePerTokenGlobalScaleForFP4Quantization(int b, int m, int n, T const* input, int const* tokensPerBatch,
    float* globalScale, int multiProcessorCount, cudaStream_t stream)
{

    static constexpr int ElemsPerVec = 16 / sizeof(T);
    TORCH_CHECK(n % (ElemsPerVec * 32) == 0 and b > 0);
    dim3 block(std::min(n / ElemsPerVec, 1024));
    dim3 grid(b, std::max(1, std::min(m, multiProcessorCount / b)));

    // Upstream launches this via cudaLaunchKernelEx purely to attach the PDL
    // (programmatic stream serialization) launch attribute; that setup is out of scope here, so the
    // same kernel is launched with the same grid/block on the current stream.
    computePerTokenGlobalScaleForFP4QuantizationKernel<T>
        <<<grid, block, 0, stream>>>(b, m, n, input, tokensPerBatch, globalScale);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

} // namespace

at::Tensor calculate_nvfp4_global_scale(at::Tensor const& input, std::optional<at::Tensor> const& tokensPerBatch)
{
    TORCH_CHECK(input.is_cuda());
    TORCH_CHECK(input.is_contiguous());

    auto const& inputShape = input.sizes();
    auto const& rank = inputShape.size();

    TORCH_CHECK(rank >= 2 && rank <= 3);

    int64_t batch_size = 1;
    int64_t token_num = 1;
    int64_t hidden_size = inputShape[rank - 1];

    if (rank == 2)
    {
        token_num = inputShape[0];
        batch_size = 1;
    }
    else if (rank == 3)
    {
        batch_size = inputShape[0];
        token_num = inputShape[1];
    }

    std::vector<int64_t> outputShape(inputShape.begin(), inputShape.end());
    outputShape[rank - 1] = 1;

    // Uninitialized, as in the original at::detail::empty_cuda call: with tokensPerBatch the
    // kernel only writes the leading meaningful rows.
    at::Tensor globalScale
        = at::empty(outputShape, at::TensorOptions().dtype(torch::kFloat32).device(input.device()));

    static int multiProcessorCount = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;

    int const* tokensPerBatchPtr = nullptr;
    if (tokensPerBatch.has_value())
    {
        TORCH_CHECK(tokensPerBatch.value().is_cuda());
        TORCH_CHECK(tokensPerBatch.value().is_contiguous());

        auto const& tokensShape = tokensPerBatch.value().sizes();
        TORCH_CHECK(tokensShape.size() == 1, "tokensPerBatch should have exactly 1 dimension");
        TORCH_CHECK(tokensShape[0] == batch_size, "tokensPerBatch first dimension must match input batch size");

        tokensPerBatchPtr = tokensPerBatch.value().data_ptr<int>();
    }

    auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());

    if (input.scalar_type() == at::ScalarType::Half)
    {
        computePerTokenGlobalScaleForFP4Quantization<half>(batch_size, token_num, hidden_size,
            reinterpret_cast<half const*>(input.data_ptr()), tokensPerBatchPtr, globalScale.data_ptr<float>(),
            multiProcessorCount, stream);
    }
    else if (input.scalar_type() == at::ScalarType::BFloat16)
    {
        computePerTokenGlobalScaleForFP4Quantization<__nv_bfloat16>(batch_size, token_num, hidden_size,
            reinterpret_cast<__nv_bfloat16 const*>(input.data_ptr()), tokensPerBatchPtr,
            globalScale.data_ptr<float>(), multiProcessorCount, stream);
    }
    else
    {
        TORCH_CHECK(false, "calculate_nvfp4_global_scale only supports input tensor with dtypes fp16/bf16.");
    }

    return globalScale;
}
"""

_CPP_SRC = r"""
at::Tensor calculate_nvfp4_global_scale(at::Tensor const& input, std::optional<at::Tensor> const& tokensPerBatch);
"""


def _build():
    return load_inline(
        name="fp4_global_scale_kernel",
        cpp_sources=_CPP_SRC,
        cuda_sources=_CUDA_SRC,
        functions=["calculate_nvfp4_global_scale"],
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
        verbose=False,
    )


_module = _build()


def optimized_impl(*, input_tensor, tokens_per_batch=None, real_token_num=None):
    global_scales = _module.calculate_nvfp4_global_scale(input_tensor, tokens_per_batch)
    if real_token_num is not None:
        global_scales = global_scales[..., :real_token_num, :]
    return global_scales
