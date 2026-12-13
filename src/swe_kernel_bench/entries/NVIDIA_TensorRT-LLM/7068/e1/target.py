# Upstream legal notices.
# Copyright (c) 2022-2025, NVIDIA CORPORATION.  All rights reserved.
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
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

"""Warp-per-row top-k selection over the last dimension of a 2D tensor."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/cub.cuh>
#include <climits>
#include <cuda/std/limits>
#include <limits>
#include <type_traits>

namespace tensorrt_llm::kernels
{
namespace detail
{
#ifdef __CUDA_ARCH__
struct arch_info
{
    static constexpr bool mIsDevice = true;
    static constexpr int mMajor = __CUDA_ARCH__ / 100;
    static constexpr int mMinor = __CUDA_ARCH__ / 10 % 10;
    static constexpr int mArch = __CUDA_ARCH__ / 10;
};
#else
struct arch_info
{
    static constexpr bool mIsDevice = false;
    static constexpr int mMajor = 0;
    static constexpr int mMinor = 0;
    static constexpr int mArch = 0;
};
#endif
} // namespace detail

namespace arch
{
struct is_device : std::bool_constant<detail::arch_info::mIsDevice>
{
};

template <int Major>
struct is_major : std::bool_constant<is_device::value && detail::arch_info::mMajor == Major>
{
};

template <int Major>
inline constexpr bool is_major_v = is_major<Major>::value;
} // namespace arch
} // namespace tensorrt_llm::kernels

namespace tensorrt_llm::kernels
{

namespace reduce_topk
{
namespace cg = cooperative_groups;
static constexpr int kWARP_SIZE = 32;
static constexpr bool kTLLM_GEN_HAS_FAST_REDUX = tensorrt_llm::kernels::arch::is_major_v<10>;

template <typename T_>
struct TopKRedType
{
    using T = T_;
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, half> || std::is_same_v<T, __nv_bfloat16>
            || std::is_same_v<T, int>,
        "Top K reduction only implemented for int, float, float16 and bfloat16");

    using TypeCmp = std::conditional_t<sizeof(T) == 4, uint64_t, uint32_t>;
    using IdxT = std::conditional_t<sizeof(T) == 4, int32_t, int16_t>;

    static constexpr int kMoveBits = (sizeof(T) == 4) ? 32 : 16;
    static constexpr int kMaxIdx = 65535;
    TypeCmp compValIdx;

    static __host__ __device__ inline TypeCmp makeCmpVal(T val, int32_t idx = 0)
    {
        auto valueBits = cub::Traits<T>::TwiddleIn(reinterpret_cast<typename cub::Traits<T>::UnsignedBits&>(val));
        TypeCmp compactTmp = reinterpret_cast<TypeCmp&>(valueBits);
        compactTmp = (compactTmp << kMoveBits) | (0xFFFF & (kMaxIdx - idx));
        // Use 65535 minus idx to give higher priority to elements with smaller indices.
        return compactTmp;
    }

    static __host__ __device__ void unpack(T& value, int32_t& index, TypeCmp cmp)
    {
        // Since “65535-idx” is always smaller than 65536 and positive, we can directly use it as the lower 16 bits
        index = kMaxIdx - static_cast<int32_t>((cmp & 0xFFFF));

        auto compactTmp = cmp >> kMoveBits;
        auto valueBits
            = cub::Traits<T>::TwiddleOut(reinterpret_cast<typename cub::Traits<T>::UnsignedBits&>(compactTmp));
        value = reinterpret_cast<T&>(valueBits);
    }

    __host__ __device__ TopKRedType() = default;

    __host__ __device__ TopKRedType(T val, int32_t idx)
        : compValIdx(makeCmpVal(val, idx))
    {
    }

    __host__ __device__ operator TypeCmp() const noexcept
    {
        return compValIdx;
    }

    __device__ inline TypeCmp reduce(cg::thread_block_tile<kWARP_SIZE> const& warp)
    {
        if constexpr (!kTLLM_GEN_HAS_FAST_REDUX || sizeof(TypeCmp) == 8)
        {
            return cg::reduce(warp, compValIdx, cg::greater<TypeCmp>{});
        }
        else
        {
            TypeCmp result;
            asm("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(result) : "r"(compValIdx));
            return result;
        }
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int K_, bool Enable_>
struct TopKIdx
{
    // by default, empty
};

template <int K_>
struct TopKIdx<K_, true>
{
    static constexpr int K = K_;
    int32_t val[K];
};

////////////////////////////////////////////////////////////////////////////////////////////////////

#define TOPK_SWAP(I, J)                                                                                                \
    {                                                                                                                  \
        auto pairMin = min(topK[I].compValIdx, topK[J].compValIdx);                                                    \
        auto pairMax = max(topK[I].compValIdx, topK[J].compValIdx);                                                    \
        topK[I].compValIdx = pairMax;                                                                                  \
        topK[J].compValIdx = pairMin;                                                                                  \
    }

template <int N, typename RedType>
struct Sort;

template <typename RedType>
struct Sort<1, RedType>
{
    static __device__ void run(RedType* topK) {}
};

template <typename RedType>
struct Sort<2, RedType>
{
    static __device__ void run(RedType* topK)
    {
        TOPK_SWAP(0, 1);
    }
};

template <typename RedType>
struct Sort<3, RedType>
{
    static __device__ void run(RedType* topK)
    {
        TOPK_SWAP(0, 1);
        TOPK_SWAP(1, 2);
        TOPK_SWAP(0, 1);
    }
};

template <typename RedType>
struct Sort<4, RedType>
{
    static __device__ void run(RedType* topK)
    {
        TOPK_SWAP(0, 2);
        TOPK_SWAP(1, 3);
        TOPK_SWAP(0, 1);
        TOPK_SWAP(2, 3);
        TOPK_SWAP(1, 2);
    }
};

template <int K, typename Type, int N, bool IsSorted = false>
__device__ void reduceTopK(cg::thread_block_tile<kWARP_SIZE> const& warp, Type (&out)[K], int32_t (&outIdx)[K],
    Type (&value)[N], int32_t (&idx)[N], Type minValue)
{
    static_assert(K > 0, "Top K must have K > 0");
    static_assert(K < kWARP_SIZE, "Top K must have K < kWARP_SIZE");
    static_assert(N > 0, "Top K must have N > 0");
    static_assert(N < 5, "Only support candidates number less than or equal to 128");
    using RedType = TopKRedType<Type>;
    RedType topK[N];
#pragma unroll
    for (int nn = 0; nn < N; ++nn)
    {
        topK[nn] = RedType{value[nn], idx[nn]};
    }

    if constexpr (!IsSorted)
    {
        Sort<N, RedType>::run(topK);
    }
    typename RedType::TypeCmp packedMax{};
#pragma unroll
    for (int kk = 0; kk < K; ++kk)
    {
        bool update = kk > 0 && packedMax == topK[0].compValIdx;
#pragma unroll
        for (int nn = 0; nn < N; ++nn)
        {
            topK[nn] = update && nn == N - 1 ? RedType{minValue, idx[nn]} : update ? topK[nn + 1] : topK[nn];
        }
        // get the next largest value
        packedMax = topK[0].reduce(warp);
        RedType::unpack(out[kk], outIdx[kk], packedMax);
    }
};

#undef TOPK_SWAP

} // namespace reduce_topk
} // namespace tensorrt_llm::kernels

namespace tensorrt_llm
{
namespace kernels
{
using SizeType32 = int32_t;

namespace moe_topk
{
namespace cg = cooperative_groups;
static constexpr int kBLOCK_SIZE = 1024;
static constexpr int kWARP_SIZE = 32;
static constexpr int kWARPS_PER_BLOCK = kBLOCK_SIZE / kWARP_SIZE;

template <typename T>
__device__ T negativeInfinity()
{
    return -INFINITY;
}

template <>
__device__ half negativeInfinity<half>()
{
    return -CUDART_INF_FP16;
}

template <>
__device__ __nv_bfloat16 negativeInfinity<__nv_bfloat16>()
{
    return -CUDART_INF_BF16;
}

/****************TopK kernel for candidate number<= 128 and K <= 8 **************** */
template <typename InputT, typename OutputT, typename IdxT, int MaxLen, int MaxTopK>
__global__ void moe_topk_kernel(
    InputT const* in, OutputT* out, IdxT* outIdx, int32_t const batchSize, int32_t const len, int32_t const topK)
{

    uint32_t const blockRank = blockIdx.x;
    uint32_t const tIdx = kBLOCK_SIZE * blockRank + threadIdx.x;
    uint32_t const warpIdx = tIdx / kWARP_SIZE;
    uint32_t const laneIdx = tIdx % kWARP_SIZE;
    uint32_t const warpNum = gridDim.x * kWARPS_PER_BLOCK;
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<kWARP_SIZE>(block);

    InputT minScore = negativeInfinity<InputT>();

    for (uint32_t tokenId = warpIdx; tokenId < batchSize; tokenId += warpNum)
    {
        auto scoreOffset = tokenId * len;
        auto outputOffset = tokenId * topK;
        InputT inputScore[MaxLen / kWARP_SIZE];
        IdxT inputIndex[MaxLen / kWARP_SIZE];

        InputT warpTopKScore[MaxTopK];
        IdxT warpTopKExpertIdx[MaxTopK];

        // Load scores and indices for this warp
        for (uint32_t i = 0; i < MaxLen / kWARP_SIZE; ++i)
        {
            auto expertIdx = i * kWARP_SIZE + laneIdx;
            inputScore[i] = expertIdx < len ? static_cast<InputT>(in[scoreOffset + expertIdx]) : minScore;
            inputIndex[i] = expertIdx;
        }

        // Reduce topK scores and indices for this warp
        tensorrt_llm::kernels::reduce_topk::reduceTopK(
            warp, warpTopKScore, warpTopKExpertIdx, inputScore, inputIndex, minScore);

        if (laneIdx < topK)
        {
            out[outputOffset + laneIdx] = static_cast<OutputT>(warpTopKScore[laneIdx]);
            outIdx[outputOffset + laneIdx] = warpTopKExpertIdx[laneIdx];
        }
    } // end for tokenId
}
} // namespace moe_topk

int nextPowerOfTwo(int num)
{
    if (num <= 0)
    {
        return 1; // Handle invalid input
    }
    int power = 1;
    while (power < num)
    {
        // Check for overflow before shifting
        if (power > INT_MAX / 2)
        {
            return power;
        }
        power <<= 1;
    }
    return power;
}

template <typename T, typename IdxT>
void moe_reduce_topk(
    T const* in, int batch_size, IdxT len, IdxT k, T* out, IdxT* out_idx, bool greater, cudaStream_t stream = 0)
{
    using InputT = T;
    using OutputT = T;
    const uint32_t max_num_blocks = 1024;
    const uint32_t num_blocks
        = std::min(static_cast<uint32_t>((batch_size - 1) / moe_topk::kWARPS_PER_BLOCK + 1), max_num_blocks);

    uint32_t max_len = nextPowerOfTwo(len) < 32 ? 32 : nextPowerOfTwo(len);
    uint32_t moe_topk = nextPowerOfTwo(k);

    auto* kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 128, 8>;

    switch (max_len)
    {
    case 32:
        switch (moe_topk)
        {
        case 1: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 32, 1>; break;
        case 2: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 32, 2>; break;
        case 4: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 32, 4>; break;
        case 8: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 32, 8>; break;
        default: kernel_instance = nullptr; break;
        }
        break;
    case 64:
        switch (moe_topk)
        {
        case 1: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 64, 1>; break;
        case 2: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 64, 2>; break;
        case 4: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 64, 4>; break;
        case 8: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 64, 8>; break;
        default: kernel_instance = nullptr; break;
        }
        break;
    case 96:
        switch (moe_topk)
        {
        case 1: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 96, 1>; break;
        case 2: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 96, 2>; break;
        case 4: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 96, 4>; break;
        case 8: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 96, 8>; break;
        default: kernel_instance = nullptr; break;
        }
        break;
    case 128:
        switch (moe_topk)
        {
        case 1: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 128, 1>; break;
        case 2: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 128, 2>; break;
        case 4: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 128, 4>; break;
        case 8: kernel_instance = &moe_topk::moe_topk_kernel<InputT, OutputT, IdxT, 128, 8>; break;
        default: kernel_instance = nullptr; break;
        }
        break;
    default: kernel_instance = nullptr; break;
    }

    dim3 moe_topk_grid_dim(num_blocks);
    dim3 moe_topk_block_dim(moe_topk::kBLOCK_SIZE);

    kernel_instance<<<moe_topk_grid_dim, moe_topk_block_dim, 0, stream>>>(in, out, out_idx, batch_size, len, k);
}

template <typename T>
void invokeTopkLastDim(SizeType32 batchSize, SizeType32 inputLength, SizeType32 k, bool is_largest,
    void const* __restrict__ input, void* __restrict__ out_val, void* __restrict__ out_idx, void* workspace,
    cudaStream_t stream)
{
    T const* in = reinterpret_cast<T const*>(input);
    T* out_val_ = reinterpret_cast<T*>(out_val);
    SizeType32* out_idx_ = reinterpret_cast<SizeType32*>(out_idx);
    moe_reduce_topk(in, batchSize, inputLength, k, out_val_, out_idx_, !is_largest, stream);
}

} // namespace kernels
} // namespace tensorrt_llm

namespace tk = tensorrt_llm::kernels;

std::tuple<at::Tensor, at::Tensor> topk_last_dim(at::Tensor const& input, int64_t k, bool is_largest)
{
    TORCH_CHECK(input.dim() == 2, "input must be 2D");
    TORCH_CHECK(input.is_cuda(), "input must be on CUDA");
    auto in = input.contiguous();
    int32_t const batchSize = static_cast<int32_t>(in.size(0));
    int32_t const inputLength = static_cast<int32_t>(in.size(1));
    int32_t const kk = static_cast<int32_t>(k);
    TORCH_CHECK(inputLength <= 128 && kk <= 8 && is_largest, "fast path requires len <= 128, k <= 8, largest");

    at::Tensor out_val = at::empty({batchSize, kk}, in.options());
    at::Tensor out_idx = at::empty({batchSize, kk}, in.options().dtype(at::kInt));

    auto stream = c10::cuda::getCurrentCUDAStream();

    switch (in.scalar_type())
    {
    case at::kFloat:
        tk::invokeTopkLastDim<float>(batchSize, inputLength, kk, is_largest, in.const_data_ptr(),
            out_val.mutable_data_ptr(), out_idx.mutable_data_ptr(), nullptr, stream);
        break;
    case at::kHalf:
        tk::invokeTopkLastDim<half>(batchSize, inputLength, kk, is_largest, in.const_data_ptr(),
            out_val.mutable_data_ptr(), out_idx.mutable_data_ptr(), nullptr, stream);
        break;
    case at::kBFloat16:
        tk::invokeTopkLastDim<__nv_bfloat16>(batchSize, inputLength, kk, is_largest, in.const_data_ptr(),
            out_val.mutable_data_ptr(), out_idx.mutable_data_ptr(), nullptr, stream);
        break;
    case at::kInt:
        tk::invokeTopkLastDim<int>(batchSize, inputLength, kk, is_largest, in.const_data_ptr(),
            out_val.mutable_data_ptr(), out_idx.mutable_data_ptr(), nullptr, stream);
        break;
    default: TORCH_CHECK(false, "unsupported dtype");
    }

    return {out_val, out_idx};
}

"""

_CPP_SRC = r"""
#include <torch/extension.h>
#include <tuple>

std::tuple<at::Tensor, at::Tensor> topk_last_dim(at::Tensor const& input, int64_t k, bool is_largest);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="topk_last_dim_moe_warp",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["topk_last_dim"],
            extra_cuda_cflags=[
                "-O3",
                "--expt-relaxed-constexpr",
                "--use_fast_math",
                # TensorRT-LLM builds this kernel without torch's __CUDA_NO_*_OPERATORS__
                # defines; negativeInfinity<half>/<__nv_bfloat16> need unary operator-.
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT162_OPERATORS__",
            ],
            verbose=False,
        )
    return _MODULE


def optimized_impl(*, input, k, is_largest):
    mod = _get_module()
    out_val, out_idx = mod.topk_last_dim(input, int(k), bool(is_largest))
    return out_val, out_idx
