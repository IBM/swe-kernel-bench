# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Per-tensor FP8 (e4m3) quantization CUDA kernel."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/all.h>

#include <cmath>

namespace vllm {

#define FP8_E4M3_MAX std::numeric_limits<c10::Float8_e4m3fn>::max()

template <typename scalar_t>
__device__ __forceinline__ c10::Float8_e4m3fn scaled_fp8_conversion(
    const scalar_t val, const float scale) {
  float x = static_cast<float>(val) / scale;
  float r = fmax(-FP8_E4M3_MAX, fmin(x, FP8_E4M3_MAX));
  return static_cast<c10::Float8_e4m3fn>(r);
}

template <typename scalar_t>
__global__ void scaled_fp8_quant_kernel(c10::Float8_e4m3fn* __restrict__ out,
                                        const scalar_t* __restrict__ input,
                                        const float* __restrict__ scale,
                                        int64_t num_elems) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  while (i < num_elems) {
    out[i] = scaled_fp8_conversion(input[i], *scale);
    i += blockDim.x * gridDim.x;
  }
}

}  // namespace vllm

void static_scaled_fp8_quant(torch::Tensor& out,    // [..., d]
                             torch::Tensor& input,  // [..., d]
                             torch::Tensor& scale)  // [1]
{
  int64_t num_tokens = input.numel() / input.size(-1);
  int64_t num_elems = input.numel();
  dim3 grid(num_tokens);
  dim3 block(1024);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_SWITCH(
      input.scalar_type(), "scaled_fp8_quant_kernel",
      AT_DISPATCH_CASE(at::ScalarType::Float, [&] {
        vllm::scaled_fp8_quant_kernel<float><<<grid, block, 0, stream>>>(
            out.data_ptr<c10::Float8_e4m3fn>(), input.data_ptr<float>(),
            scale.data_ptr<float>(), num_elems);
      })
      AT_DISPATCH_CASE(at::ScalarType::Half, [&] {
        vllm::scaled_fp8_quant_kernel<c10::Half><<<grid, block, 0, stream>>>(
            out.data_ptr<c10::Float8_e4m3fn>(), input.data_ptr<c10::Half>(),
            scale.data_ptr<float>(), num_elems);
      })
      AT_DISPATCH_CASE(at::ScalarType::BFloat16, [&] {
        vllm::scaled_fp8_quant_kernel<c10::BFloat16>
            <<<grid, block, 0, stream>>>(
                out.data_ptr<c10::Float8_e4m3fn>(),
                input.data_ptr<c10::BFloat16>(), scale.data_ptr<float>(),
                num_elems);
      }));
}
"""

_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="fp8_quant_scalar",
            cpp_sources=(
                "void static_scaled_fp8_quant(torch::Tensor& out, "
                "torch::Tensor& input, torch::Tensor& scale);"),
            cuda_sources=_CUDA_SRC,
            functions=["static_scaled_fp8_quant"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _MODULE


def source_impl(*, input: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(input, dtype=torch.float8_e4m3fn)
    _module().static_scaled_fp8_quant(out, input, scale)
    return out
