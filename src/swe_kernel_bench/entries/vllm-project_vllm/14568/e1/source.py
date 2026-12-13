# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

# Unpermute the grouped-GEMM output, apply the topk routing weights and reduce
# down to one row per token.
import torch
from torch.utils.cpp_extension import load_inline

_MOE_SUM_CUDA = r"""
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/ATen.h>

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

void moe_sum(torch::Tensor& input,   // [num_tokens, topk, hidden_size]
             torch::Tensor& output)  // [num_tokens, hidden_size]
{
  const int hidden_size = input.size(-1);
  const int num_tokens = output.numel() / hidden_size;
  const int topk = input.size(1);

  dim3 grid(num_tokens);
  dim3 block(std::min(hidden_size, 1024));
  const at::cuda::OptionalCUDAGuard device_guard(device_of(output));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  switch (topk) {
    case 2:
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::ScalarType::Half, at::ScalarType::BFloat16, input.scalar_type(),
          "moe_sum_kernel", [&] {
            vllm::moe::moe_sum_kernel<scalar_t, 2><<<grid, block, 0, stream>>>(
                output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                hidden_size);
          });
      break;

    case 3:
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::ScalarType::Half, at::ScalarType::BFloat16, input.scalar_type(),
          "moe_sum_kernel", [&] {
            vllm::moe::moe_sum_kernel<scalar_t, 3><<<grid, block, 0, stream>>>(
                output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                hidden_size);
          });
      break;

    case 4:
      AT_DISPATCH_FLOATING_TYPES_AND2(
          at::ScalarType::Half, at::ScalarType::BFloat16, input.scalar_type(),
          "moe_sum_kernel", [&] {
            vllm::moe::moe_sum_kernel<scalar_t, 4><<<grid, block, 0, stream>>>(
                output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                hidden_size);
          });
      break;

    default:
      at::sum_out(output, input, 1);
      break;
  }
}
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = load_inline(
            name="moe_sum_baseline",
            cpp_sources=[
                "void moe_sum(torch::Tensor& input, torch::Tensor& output);"
            ],
            cuda_sources=[_MOE_SUM_CUDA],
            functions=["moe_sum"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _module


def _moe_unpermute_and_reduce(
    out: torch.Tensor,
    curr_hidden: torch.Tensor,
    inv_perm: torch.Tensor,
    topk_weight: torch.Tensor,
) -> None:
    """
    Unpermute the final result and apply topk_weights, then perform the final
    reduction on the hidden states.
    """
    M, topk = topk_weight.shape
    K = curr_hidden.shape[1]
    curr_hidden = curr_hidden[inv_perm, ...]
    curr_hidden = curr_hidden.view(-1, topk, K)
    curr_hidden.mul_(topk_weight.view(M, -1, 1))
    _get_module().moe_sum(curr_hidden, out)


def source_impl(*, permuted_hidden_states, topk_weights, topk_ids,
                src_row_id2dst_row_id_map, expert_first_token_offset, inv_perm,
                topk, n_expert, n_local_expert):
    n_token = topk_weights.shape[0]
    n_hidden = permuted_hidden_states.shape[-1]
    out = torch.empty((n_token, n_hidden),
                      dtype=permuted_hidden_states.dtype,
                      device=permuted_hidden_states.device)
    _moe_unpermute_and_reduce(out, permuted_hidden_states, inv_perm,
                              topk_weights)
    return out
