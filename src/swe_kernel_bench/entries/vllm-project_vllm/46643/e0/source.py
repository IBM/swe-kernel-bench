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
namespace moe {

template <typename scalar_t, int TOPK>
__global__ void moe_sum_kernel(
    scalar_t* __restrict__ out,          // [..., d]
    const scalar_t* __restrict__ input,  // [..., topk, d]
    const int d) {
  const int64_t token_idx = blockIdx.x;
  for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x) {
    scalar_t x = 0.0;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      x += VLLM_LDG(&input[token_idx * TOPK * d + k * d + idx]);
    }
    out[token_idx * d + idx] = x;
  }
}

}  // namespace moe
}  // namespace vllm

void moe_sum(at::Tensor& input,   // [num_tokens, topk, hidden_size]
             at::Tensor& output)  // [num_tokens, hidden_size]
{
  const int hidden_size = input.size(-1);
  const auto num_tokens = output.numel() / hidden_size;
  const int topk = input.size(1);

  dim3 grid(num_tokens);
  dim3 block(std::min(hidden_size, 1024));
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(output));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  switch (topk) {
    case 2:
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::ScalarType::Half, at::ScalarType::BFloat16,
          input.scalar_type(), "moe_sum_kernel", [&] {
            vllm::moe::moe_sum_kernel<scalar_t, 2><<<grid, block, 0, stream>>>(
                output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                hidden_size);
          });
      break;

    case 3:
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::ScalarType::Half, at::ScalarType::BFloat16,
          input.scalar_type(), "moe_sum_kernel", [&] {
            vllm::moe::moe_sum_kernel<scalar_t, 3><<<grid, block, 0, stream>>>(
                output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                hidden_size);
          });
      break;

    case 4:
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::ScalarType::Half, at::ScalarType::BFloat16,
          input.scalar_type(), "moe_sum_kernel", [&] {
            vllm::moe::moe_sum_kernel<scalar_t, 4><<<grid, block, 0, stream>>>(
                output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                hidden_size);
          });
      break;

    default:
      at::sum_out(output, input, {1});
      break;
  }
}
"""

_CPP_SRC = "void moe_sum(at::Tensor& input, at::Tensor& output);"

_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        _MOD = load_inline(
            name="moe_sum_baseline",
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


def _build_dir():
    d = os.path.join(
        os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_ext"),
        "moe_sum_baseline",
    )
    os.makedirs(d, exist_ok=True)
    return d


def source_impl(*, input, output):
    _mod().moe_sum(input, output)
    return output
