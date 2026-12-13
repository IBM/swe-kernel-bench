# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Upstream attribution: sgl-project/sglang.
#
# End upstream legal notices.

"""silu_and_mul followed by per-token-group FP8 quantization with column-major scales."""

import functools

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

FP8_DTYPE = torch.float8_e4m3fn
GROUP_SIZE = 128


_ACT_CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/all.h>

#include <cmath>

namespace act {

template <typename T>
__device__ __forceinline__ T silu_kernel(const T& x) {
  // x * sigmoid(x)
  return (T)(((float)x) / (1.0f + expf((float)-x)));
}

template <typename scalar_t, scalar_t (*ACT_FN)(const scalar_t&)>
__global__ void act_and_mul_kernel(scalar_t* __restrict__ out,
                                   const scalar_t* __restrict__ input,
                                   const int d) {
  const int64_t token_idx = blockIdx.x;
  for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x) {
    const scalar_t x = __ldg(&input[token_idx * 2 * d + idx]);
    const scalar_t y = __ldg(&input[token_idx * 2 * d + d + idx]);
    out[token_idx * d + idx] = ACT_FN(x) * y;
  }
}

}  // namespace act

template <typename scalar_t>
void launch_act_and_mul(torch::Tensor& out, torch::Tensor& input, int d,
                        int64_t num_tokens, cudaStream_t stream) {
  dim3 grid(num_tokens);
  dim3 block(std::min(d, 1024));
  act::act_and_mul_kernel<scalar_t, act::silu_kernel<scalar_t>>
      <<<grid, block, 0, stream>>>(out.data_ptr<scalar_t>(),
                                   input.data_ptr<scalar_t>(), d);
}

void silu_and_mul(torch::Tensor& out, torch::Tensor& input) {
  int d = input.size(-1) / 2;
  int64_t num_tokens = input.numel() / input.size(-1);
  if (num_tokens == 0) {
    return;
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (input.scalar_type() == at::ScalarType::BFloat16) {
    launch_act_and_mul<at::BFloat16>(out, input, d, num_tokens, stream);
  } else if (input.scalar_type() == at::ScalarType::Half) {
    launch_act_and_mul<at::Half>(out, input, d, num_tokens, stream);
  } else if (input.scalar_type() == at::ScalarType::Float) {
    launch_act_and_mul<float>(out, input, d, num_tokens, stream);
  } else {
    TORCH_CHECK(false, "unsupported dtype for silu_and_mul");
  }
}
"""


@functools.lru_cache(maxsize=1)
def _act_module():
    return load_inline(
        name="silu_and_mul_baseline",
        cpp_sources="void silu_and_mul(torch::Tensor& out, torch::Tensor& input);",
        cuda_sources=_ACT_CUDA_SRC,
        functions=["silu_and_mul"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


@triton.jit
def _per_token_group_quant_fp8_colmajor(
    # Pointers to inputs and output
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    group_size,
    # Num columns of y
    y_num_columns,
    y_row_stride,
    # Stride from one column to the next of y_s
    y_s_col_stride,
    # Avoid to divide zero
    eps,
    # Information for float8
    fp8_min,
    fp8_max,
    use_ue8m0: tl.constexpr,
    # Meta-parameters
    BLOCK: tl.constexpr,
):
    """A Triton-accelerated function to perform per-token-group
    quantization on a tensor.
    This function converts the tensor values into float8 values.
    """
    groups_per_row = y_num_columns // group_size

    # Map the program id to the row of X and Y it should compute.
    g_id = tl.program_id(0)
    row = g_id // groups_per_row
    row_g_id = g_id % groups_per_row

    # Ensure offset calculations use int64 to prevent overflow
    y_ptr_offset = (row.to(tl.int64) * y_row_stride) + (
        row_g_id.to(tl.int64) * group_size
    )
    y_ptr += y_ptr_offset

    y_q_ptr_offset = g_id.to(tl.int64) * group_size
    y_q_ptr += y_q_ptr_offset

    # Convert g_id the flattened block coordinate to 2D so we can index
    # into the output y_scales matrix
    blocks_per_row = y_num_columns // group_size
    scale_col = g_id % blocks_per_row
    scale_row = g_id // blocks_per_row
    # Ensure offset calculation uses int64 for y_s_ptr
    y_s_ptr_offset = (scale_col.to(tl.int64) * y_s_col_stride) + scale_row.to(tl.int64)
    y_s_ptr += y_s_ptr_offset

    cols = tl.arange(0, BLOCK)  # group_size <= BLOCK
    mask = cols < group_size

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # Quant
    _absmax = tl.maximum(tl.max(tl.abs(y)), eps)
    scale_raw = _absmax / fp8_max
    y_s = tl.math.exp2(tl.ceil(tl.log2(scale_raw))) if use_ue8m0 else scale_raw
    y_q = tl.clamp(y / y_s, fp8_min, fp8_max).to(y_q_ptr.dtype.element_ty)

    tl.store(y_q_ptr + cols, y_q, mask=mask)
    tl.store(y_s_ptr, y_s)


def _per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    out_q: torch.Tensor,
    eps: float = 1e-10,
    use_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.shape[-1] % group_size == 0
    assert x.stride(-1) == 1, "`x` groups must be contiguous"

    finfo = torch.finfo(FP8_DTYPE)
    fp8_min = finfo.min
    fp8_max = finfo.max

    assert out_q.shape == x.shape and out_q.dtype == FP8_DTYPE
    x_q = out_q

    # Allocate the scale tensor in column-major format.
    shape = (x.shape[-1] // group_size,) + x.shape[:-1]
    x_s = torch.empty(shape, device=x.device, dtype=torch.float32).permute(-1, -2)

    M = x.numel() // group_size
    N = group_size
    BLOCK = triton.next_power_of_2(N)
    # heuristics for number of warps
    num_warps = min(max(BLOCK // 256, 1), 8)
    num_stages = 1

    _per_token_group_quant_fp8_colmajor[(M,)](
        x,
        x_q,
        x_s,
        group_size,
        x.shape[1],
        x.stride(0),
        x_s.stride(1),
        eps=eps,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        use_ue8m0=use_ue8m0,
        BLOCK=BLOCK,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return x_q, x_s


def source_impl(
    *,
    input: torch.Tensor,
    output: torch.Tensor,
    act_out: torch.Tensor,
    use_ue8m0: bool = False,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    _act_module().silu_and_mul(act_out, input)
    return _per_token_group_quant_fp8(
        act_out, GROUP_SIZE, output, eps=eps, use_ue8m0=use_ue8m0
    )
