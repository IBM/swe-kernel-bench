# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Sum MoE expert outputs over the topk axis."""

import os

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#define VLLM_LDG(arg) __ldg(arg)

namespace vllm {

// Vectorization containers
template <typename scalar_t, size_t vec_size>
struct __align__(vec_size * sizeof(scalar_t)) vec_n_t {
  scalar_t val[vec_size];
};

namespace moe {

// Reduce the topk expert outputs per token (summed in fp32). The output is
// dense [num_tokens, d]; the input is addressed by its strides so non-
// contiguous inputs work without a copy. A 16B-vectorized path is used when
// the hidden dim is contiguous (innermost stride 1) and aligned; otherwise a
// scalar kernel reads via arbitrary strides. topk is a compile-time constant
// for common values and runtime otherwise.

// Elements per 16-byte vector (8 for bf16/fp16, 4 for fp32).
template <typename scalar_t>
constexpr int MOE_SUM_VEC = 16 / sizeof(scalar_t);

template <typename scalar_t, int TOPK>
__global__ void moe_sum_vec_kernel(
    scalar_t* __restrict__ out,          // [num_tokens, d], contiguous
    const scalar_t* __restrict__ input,  // [num_tokens, topk, d], d contiguous
    const int64_t num_tokens, const int d, const int64_t stride_token,
    const int64_t stride_topk) {
  using vec_t = vllm::vec_n_t<scalar_t, MOE_SUM_VEC<scalar_t>>;  // 16-byte pack
  constexpr int VEC = MOE_SUM_VEC<scalar_t>;
  const int64_t n_vec = d / VEC;
  const int64_t total = num_tokens * n_vec;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t token = i / n_vec;
    const int64_t v = i % n_vec;
    const scalar_t* in_tok = input + token * stride_token + v * VEC;

    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = 0.f;

#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      vec_t packed = *reinterpret_cast<const vec_t*>(in_tok + k * stride_topk);
#pragma unroll
      for (int j = 0; j < VEC; ++j) acc[j] += static_cast<float>(packed.val[j]);
    }

    vec_t outp;
#pragma unroll
    for (int j = 0; j < VEC; ++j) outp.val[j] = static_cast<scalar_t>(acc[j]);
    *reinterpret_cast<vec_t*>(out + token * d + v * VEC) = outp;
  }
}

// Runtime-topk variant of the above.
template <typename scalar_t>
__global__ void moe_sum_vec_dynamic_kernel(
    scalar_t* __restrict__ out,          // [num_tokens, d], contiguous
    const scalar_t* __restrict__ input,  // [num_tokens, topk, d], d contiguous
    const int64_t num_tokens, const int d, const int topk,
    const int64_t stride_token, const int64_t stride_topk) {
  using vec_t = vllm::vec_n_t<scalar_t, MOE_SUM_VEC<scalar_t>>;
  constexpr int VEC = MOE_SUM_VEC<scalar_t>;
  const int64_t n_vec = d / VEC;
  const int64_t total = num_tokens * n_vec;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t token = i / n_vec;
    const int64_t v = i % n_vec;
    const scalar_t* in_tok = input + token * stride_token + v * VEC;

    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = 0.f;

    for (int k = 0; k < topk; ++k) {
      vec_t packed = *reinterpret_cast<const vec_t*>(in_tok + k * stride_topk);
#pragma unroll
      for (int j = 0; j < VEC; ++j) acc[j] += static_cast<float>(packed.val[j]);
    }

    vec_t outp;
#pragma unroll
    for (int j = 0; j < VEC; ++j) outp.val[j] = static_cast<scalar_t>(acc[j]);
    *reinterpret_cast<vec_t*>(out + token * d + v * VEC) = outp;
  }
}

// Stride-aware scalar fallback: handles unaligned/non-vectorizable hidden dims
// (including a non-contiguous hidden stride) via per-element strided reads.
template <typename scalar_t>
__global__ void moe_sum_scalar_kernel(
    scalar_t* __restrict__ out,          // [num_tokens, d], contiguous
    const scalar_t* __restrict__ input,  // [num_tokens, topk, d]
    const int d, const int topk, const int64_t stride_token,
    const int64_t stride_topk, const int64_t stride_hidden) {
  const int64_t token_idx = blockIdx.x;
  const scalar_t* in_tok = input + token_idx * stride_token;
  for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x) {
    float x = 0.f;
    for (int k = 0; k < topk; ++k) {
      x += static_cast<float>(
          VLLM_LDG(&in_tok[k * stride_topk + idx * stride_hidden]));
    }
    out[token_idx * d + idx] = static_cast<scalar_t>(x);
  }
}

}  // namespace moe
}  // namespace vllm

void moe_sum(at::Tensor& input,   // [num_tokens, topk, hidden_size]
             at::Tensor& output)  // [num_tokens, hidden_size]
{
  // Output is dense and written in place, so it must be contiguous. The input
  // is read by its strides (no copy); only the hidden dim needs to be
  // contiguous to take the vectorized path.
  TORCH_CHECK(output.is_contiguous(), "moe_sum expects a contiguous output");

  const int hidden_size = input.size(-1);
  const int64_t num_tokens = output.numel() / hidden_size;
  const int topk = input.size(1);
  const int64_t stride_token = input.stride(0);
  const int64_t stride_topk = input.stride(1);
  const int64_t stride_hidden = input.stride(2);

  const c10::cuda::OptionalCUDAGuard device_guard(device_of(output));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

#define LAUNCH_MOE_SUM_VEC(TOPK)                \
  vllm::moe::moe_sum_vec_kernel<scalar_t, TOPK> \
      <<<grid, dim3(block), 0, stream>>>(       \
          out_ptr, in_ptr, num_tokens, hidden_size, stride_token, stride_topk)

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, input.scalar_type(),
      "moe_sum", [&] {
    constexpr int VEC = vllm::moe::MOE_SUM_VEC<scalar_t>;
    constexpr int WIDTH = VEC * sizeof(scalar_t);  // 16 bytes
    auto* out_ptr = output.data_ptr<scalar_t>();
    const auto* in_ptr = input.data_ptr<scalar_t>();

    // Vectorize along hidden only when it is contiguous (innermost stride 1),
    // a whole number of vectors, and every row offset stays 16B-aligned.
    const bool can_vec = (stride_hidden == 1) && (hidden_size % VEC == 0) &&
                         (stride_token % VEC == 0) &&
                         (stride_topk % VEC == 0) &&
                         (reinterpret_cast<uintptr_t>(in_ptr) % WIDTH == 0) &&
                         (reinterpret_cast<uintptr_t>(out_ptr) % WIDTH == 0);
    if (can_vec) {
      const int64_t n_vec = hidden_size / VEC;
      const int64_t total = num_tokens * n_vec;
      const int block = 256;
      const dim3 grid(std::min<int64_t>((total + block - 1) / block, 65535));
      switch (topk) {
        case 1:
          LAUNCH_MOE_SUM_VEC(1);
          break;
        case 2:
          LAUNCH_MOE_SUM_VEC(2);
          break;
        case 4:
          LAUNCH_MOE_SUM_VEC(4);
          break;
        case 6:
          LAUNCH_MOE_SUM_VEC(6);
          break;
        case 8:
          LAUNCH_MOE_SUM_VEC(8);
          break;
        case 9:
          LAUNCH_MOE_SUM_VEC(9);
          break;
        default:
          vllm::moe::moe_sum_vec_dynamic_kernel<scalar_t>
              <<<grid, dim3(block), 0, stream>>>(out_ptr, in_ptr, num_tokens,
                                                 hidden_size, topk,
                                                 stride_token, stride_topk);
          break;
      }
    } else {
      dim3 grid(num_tokens);
      dim3 block(std::min(hidden_size, 1024));
      vllm::moe::moe_sum_scalar_kernel<scalar_t><<<grid, block, 0, stream>>>(
          out_ptr, in_ptr, hidden_size, topk, stride_token, stride_topk,
          stride_hidden);
    }
  });
#undef LAUNCH_MOE_SUM_VEC
}
"""

_CPP_SRC = "void moe_sum(at::Tensor& input, at::Tensor& output);"

_MOD = None


def _build_dir():
    d = os.path.join(
        os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_ext"),
        "moe_sum_vectorized",
    )
    os.makedirs(d, exist_ok=True)
    return d


def _mod():
    global _MOD
    if _MOD is None:
        _MOD = load_inline(
            name="moe_sum_vectorized",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["moe_sum"],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                # vLLM builds these kernels without torch's restricting macros,
                # so bf16/half arithmetic operators are available.
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
            ],
            verbose=False,
            build_directory=_build_dir(),
        )
    return _MOD


def optimized_impl(*, input, output):
    _mod().moe_sum(input, output)
    return output
