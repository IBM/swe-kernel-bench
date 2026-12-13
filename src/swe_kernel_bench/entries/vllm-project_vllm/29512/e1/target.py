# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/all.h>

#include <cmath>

#define VLLM_LDG(arg) __ldg(arg)

#define VLLM_DISPATCH_CASE_FLOATING_TYPES(...)         \
  AT_DISPATCH_CASE(at::ScalarType::Float, __VA_ARGS__) \
  AT_DISPATCH_CASE(at::ScalarType::Half, __VA_ARGS__)  \
  AT_DISPATCH_CASE(at::ScalarType::BFloat16, __VA_ARGS__)

#define VLLM_DISPATCH_FLOATING_TYPES(TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(TYPE, NAME, VLLM_DISPATCH_CASE_FLOATING_TYPES(__VA_ARGS__))

namespace vllm {

template <typename T>
__device__ __forceinline__ T swigluoai_and_mul(const T& gate, const T& up,
                                               float alpha, float limit) {
  // Clamp gate to (-inf, limit] and up to [-limit, limit]
  const float g = fminf((float)gate, limit);
  const float u = fmaxf(fminf((float)up, limit), -limit);
  // glu = gate * sigmoid(gate * alpha), then return (up + 1) * glu
  return (T)((u + 1.0f) * g / (1.0f + expf(-g * alpha)));
}

// Interleaved gate/up: input has [gate0, up0, gate1, up1, ...].
template <typename scalar_t,
          scalar_t (*ACT_FN)(const scalar_t&, const scalar_t&, const float,
                             const float)>
__global__ void swigluoai_and_mul_kernel(
    scalar_t* __restrict__ out,          // [..., d]
    const scalar_t* __restrict__ input,  // [..., 2 * d] (interleaved)
    const int d, const float alpha, const float limit) {
  // For interleaved data: input has 2*d elements per token (gate/up pairs)
  // output has d elements per token
  constexpr int VEC_SIZE = 16 / sizeof(scalar_t);
  constexpr int PAIRS = VEC_SIZE / 2;  // Number of gate/up pairs per int4 load
  const int64_t token_idx = blockIdx.x;
  const scalar_t* in_ptr = input + token_idx * 2 * d;
  scalar_t* out_ptr = out + token_idx * d;

  // Fast path: vectorized loop
  // Each int4 load gives VEC_SIZE elements = PAIRS gate/up pairs
  // Each int2 store writes PAIRS output elements
  const int4* in_vec = reinterpret_cast<const int4*>(in_ptr);
  int2* out_vec = reinterpret_cast<int2*>(out_ptr);
  const int num_vecs = d / PAIRS;
  const int vec_end = num_vecs * PAIRS;

  for (int i = threadIdx.x; i < num_vecs; i += blockDim.x) {
    int4 v = VLLM_LDG(&in_vec[i]);
    int2 r;
    auto* vp = reinterpret_cast<scalar_t*>(&v);
    auto* rp = reinterpret_cast<scalar_t*>(&r);
#pragma unroll
    for (int j = 0; j < PAIRS; j++) {
      rp[j] = ACT_FN(vp[2 * j], vp[2 * j + 1], alpha, limit);
    }
    out_vec[i] = r;
  }
  // Scalar cleanup for remaining elements
  for (int i = vec_end + threadIdx.x; i < d; i += blockDim.x) {
    out_ptr[i] = ACT_FN(VLLM_LDG(&in_ptr[2 * i]), VLLM_LDG(&in_ptr[2 * i + 1]),
                        alpha, limit);
  }
}

}  // namespace vllm

#define LAUNCH_SIGLUOAI_AND_MUL(KERNEL, ALPHA, LIMIT)                          \
  int d = input.size(-1) / 2;                                                  \
  int64_t num_tokens = input.numel() / input.size(-1);                         \
  dim3 grid(num_tokens);                                                       \
  dim3 block(std::min(d, 1024));                                               \
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));            \
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();               \
  VLLM_DISPATCH_FLOATING_TYPES(                                                \
      input.scalar_type(), "clamp_swiglu_kernel_with_params", [&] {            \
        vllm::swigluoai_and_mul_kernel<scalar_t, KERNEL<scalar_t>>             \
            <<<grid, block, 0, stream>>>(out.data_ptr<scalar_t>(),             \
                                         input.data_ptr<scalar_t>(), d, ALPHA, \
                                         LIMIT);                               \
      });

void swigluoai_and_mul(torch::Tensor& out,    // [..., d]
                       torch::Tensor& input,  // [..., 2 * d]
                       double alpha, double limit) {
  LAUNCH_SIGLUOAI_AND_MUL(vllm::swigluoai_and_mul, alpha, limit);
}
"""

_CPP_SRC = r"""
void swigluoai_and_mul(torch::Tensor& out, torch::Tensor& input, double alpha,
                       double limit);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="swigluoai_and_mul_vec_ext",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["swigluoai_and_mul"],
            extra_cuda_cflags=["-O3"],
        )
    return _MODULE


def optimized_impl(*, x: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    d = x.shape[-1] // 2
    output_shape = x.shape[:-1] + (d,)
    out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    _get_module().swigluoai_and_mul(out, x, alpha, limit)
    return out
