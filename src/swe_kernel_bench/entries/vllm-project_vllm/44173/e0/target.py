# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Fused SiLU(gate)*up + per-(token, group) FP8/INT8 quantization CUDA kernel."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cmath>
#include <limits>

// ---------------------------------------------------------------------------
// Quantization utilities: adjusted maximum values and minimum scaling factors.
// ---------------------------------------------------------------------------
template <typename T,
          typename = std::enable_if_t<std::is_same_v<T, c10::Float8_e4m3fn> ||
                                      std::is_same_v<T, int8_t>>>
struct quant_type_max {
  static constexpr T val() { return std::numeric_limits<T>::max(); }
};

template <typename T>
C10_HOST_DEVICE static constexpr T quant_type_max_v = quant_type_max<T>::val();

template <typename T,
          typename = std::enable_if_t<std::is_same_v<T, c10::Float8_e4m3fn> ||
                                      std::is_same_v<T, int8_t>>>
struct min_scaling_factor {
  C10_DEVICE C10_ALWAYS_INLINE static float val() {
    return 1.0f / (static_cast<float>(quant_type_max_v<T>) * 512.0f);
  }
};

template <>
struct min_scaling_factor<int8_t> {
  C10_DEVICE C10_ALWAYS_INLINE static float val() {
    return std::numeric_limits<float>::epsilon();
  }
};

// ---------------------------------------------------------------------------
// float -> quant datatype conversion helpers
// ---------------------------------------------------------------------------
static __device__ __forceinline__ int8_t float_to_int8_rn(float const x) {
  uint32_t dst;
  asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(dst) : "f"(x));
  return reinterpret_cast<const int8_t&>(dst);
}

template <typename fp8_type>
static __device__ __forceinline__ fp8_type float_to_fp8(float const x) {
  float const r = fmax(-static_cast<float>(quant_type_max_v<fp8_type>),
                       fmin(x, static_cast<float>(quant_type_max_v<fp8_type>)));
  return static_cast<fp8_type>(r);
}

namespace vllm {

template <typename quant_type_t, bool is_scale_inverted, typename enable = void>
struct ScaledQuant;

template <typename quant_type_t, bool is_scale_inverted>
struct ScaledQuant<
    quant_type_t, is_scale_inverted,
    typename std::enable_if_t<std::is_same_v<quant_type_t, int8_t>>> {
  static __device__ __forceinline__ quant_type_t quant_fn(float const x,
                                                          float const scale) {
    if constexpr (is_scale_inverted) {
      return float_to_int8_rn(x * scale);
    } else {
      return float_to_int8_rn(x / scale);
    }
  }
};

template <typename quant_type_t, bool is_scale_inverted>
struct ScaledQuant<
    quant_type_t, is_scale_inverted,
    typename std::enable_if_t<std::is_same_v<quant_type_t, c10::Float8_e4m3fn>>> {
  static __device__ __forceinline__ quant_type_t quant_fn(float const x,
                                                          float const scale) {
    if constexpr (is_scale_inverted) {
      return float_to_fp8<quant_type_t>(x * scale);
    } else {
      return float_to_fp8<quant_type_t>(x / scale);
    }
  }
};

// Logic: one WARP per (token, group). Each of the 32 lanes owns EPT =
// group_size / 32 contiguous elements, sweeps the group in a single coalesced
// wide vector load (gate and up), and the per-group abs-max is a pure
// warp-shuffle reduction -- no shared memory and no __syncthreads.
// kWarpsPerBlock groups are packed into one 128-thread block.
constexpr int kWarpsPerBlock = 4;  // 4 groups per 128-thread block

template <typename scalar_t, typename scalar_out_t, bool is_scale_transposed,
          int32_t group_size>
__global__ void
__launch_bounds__(kWarpsPerBlock * 32) silu_and_mul_per_block_quant_kernel(
    scalar_out_t* __restrict__ out,  // Output: [num_tokens, hidden_size] in
                                     // FP8/INT8
    float* __restrict__ scales,      // Output: [num_tokens, hidden_size /
                                 // group_size] or [hidden_size / group_size,
                                 // num_tokens]
    scalar_t const* __restrict__ input,  // Input: [num_tokens, hidden_size * 2]
    float const* scale_ub,               // Optional scale upper bound
    int32_t const hidden_size  // Output hidden size (input is 2x this)
) {
  static_assert((group_size & (group_size - 1)) == 0,
                "group_size must be a power of 2 for correct reduction");
  static_assert(group_size % 32 == 0,
                "group_size must be a multiple of the warp size");
  // Elements per thread: 2 for group_size=64, 4 for group_size=128. Each maps
  // to a single vector load/store per lane (4B/8B in, 2B/4B out).
  constexpr int EPT = group_size / 32;

  int const tid = threadIdx.x;
  int const warp_id = tid >> 5;
  int const lane_id = tid & 31;
  int const token_idx = blockIdx.x;
  int const num_tokens = gridDim.x;
  // num_groups is no longer gridDim.y (we pack kWarpsPerBlock groups per
  // block), so recover it from the compile-time group_size.
  int const num_groups = hidden_size / group_size;
  int const group_idx = blockIdx.y * kWarpsPerBlock + warp_id;
  if (group_idx >= num_groups) return;  // whole warp exits together (no sync)

  // Input layout: [gate || up] concatenated along the last dimension. Each lane
  // owns the EPT contiguous elements at group_start + lane_id * EPT, so the
  // warp reads the whole group as one fully-coalesced wide load for gate and
  // for up.
  int const input_stride = hidden_size * 2;
  int const group_start = group_idx * group_size;
  int const lane_base = group_start + lane_id * EPT;
  scalar_t const* token_input_gate =
      input + token_idx * input_stride + lane_base;
  scalar_t const* token_input_up = token_input_gate + hidden_size;
  scalar_out_t* token_output = out + token_idx * hidden_size + lane_base;

  // Scale pointer for this group
  float* group_scale_ptr = is_scale_transposed
                               ? scales + group_idx * num_tokens + token_idx
                               : scales + token_idx * num_groups + group_idx;

  // Step 1: one wide vector load per lane for gate and up, then SiLU(gate) * up
  // in fp32. (group_start and hidden_size are both multiples of EPT because
  // group_size = 32 * EPT divides hidden_size, so these loads are aligned.)
  struct alignas(sizeof(scalar_t) * EPT) InVec {
    scalar_t v[EPT];
  };
  InVec const gate_v = *reinterpret_cast<InVec const*>(token_input_gate);
  InVec const up_v = *reinterpret_cast<InVec const*>(token_input_up);

  float result[EPT];  // SiLU(gate) * up, kept in registers
  float thread_max = 0.0f;
#pragma unroll
  for (int k = 0; k < EPT; ++k) {
    float gate = static_cast<float>(gate_v.v[k]);
    float up = static_cast<float>(up_v.v[k]);
    float sigmoid_gate = 1.0f / (1.0f + expf(-gate));
    float silu_gate = gate * sigmoid_gate;
    result[k] = silu_gate * up;
    thread_max = fmaxf(thread_max, fabsf(result[k]));
  }

  // Step 2: per-group abs-max via warp-shuffle. fmaxf is order-invariant, so
  // the group max (and therefore the scale) is bit-identical to a tree
  // reduction.
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    thread_max =
        fmaxf(thread_max, __shfl_xor_sync(0xffffffffu, thread_max, offset));
  }

  // Step 3: compute the group scale in registers; lane 0 writes it to global.
  float const group_max = thread_max;
  float const quant_range = static_cast<float>(quant_type_max_v<scalar_out_t>);
  float group_scale = group_max / quant_range;

  // Apply scale upper bound if provided
  if (scale_ub != nullptr) {
    group_scale = fminf(group_scale, *scale_ub);
  }

  // Use minimum safe scaling factor
  group_scale = fmaxf(group_scale, min_scaling_factor<scalar_out_t>::val());

  if (lane_id == 0) {
    *group_scale_ptr = group_scale;
  }

  // Step 4: quantize the EPT owned elements and write them with one wide store.
  struct alignas(sizeof(scalar_out_t) * EPT) OutVec {
    scalar_out_t q[EPT];
  };
  OutVec out_v;
#pragma unroll
  for (int k = 0; k < EPT; ++k) {
    out_v.q[k] = vllm::ScaledQuant<scalar_out_t, false>::quant_fn(result[k],
                                                                  group_scale);
  }
  *reinterpret_cast<OutVec*>(token_output) = out_v;
}

}  // namespace vllm

#define DISPATCH_GROUP_SIZE(gs_val, GS, ...)             \
  [&] {                                                  \
    if (gs_val == 128) {                                 \
      constexpr int32_t GS = 128;                        \
      return __VA_ARGS__();                              \
    } else {                                             \
      constexpr int32_t GS = 64;                         \
      return __VA_ARGS__();                              \
    }                                                    \
  }()

#define DISPATCH_BOOL(b_val, B, ...) \
  [&] {                              \
    if (b_val) {                     \
      constexpr bool B = true;       \
      return __VA_ARGS__();          \
    } else {                         \
      constexpr bool B = false;      \
      return __VA_ARGS__();          \
    }                                \
  }()

void silu_and_mul_per_block_quant(at::Tensor& out, at::Tensor const& input,
                                  at::Tensor& scales, int64_t group_size,
                                  std::optional<at::Tensor> scale_ub,
                                  bool is_scale_transposed) {
  TORCH_CHECK(out.scalar_type() == at::ScalarType::Float8_e4m3fn ||
              out.scalar_type() == at::ScalarType::Char);
  TORCH_CHECK(out.is_contiguous() && input.is_contiguous());
  TORCH_CHECK(input.scalar_type() == at::ScalarType::Half ||
                  input.scalar_type() == at::ScalarType::BFloat16,
              "Input must be FP16 or BF16");
  TORCH_CHECK(scales.scalar_type() == at::ScalarType::Float);
  TORCH_CHECK(group_size == 128 || group_size == 64,
              "Unsupported group size: ", group_size);

  int32_t hidden_size = out.size(-1);
  auto num_tokens = input.size(0);
  int32_t num_groups = hidden_size / group_size;

  TORCH_CHECK(input.size(-1) == hidden_size * 2,
              "input last dim must be 2x output hidden_size");
  TORCH_CHECK(hidden_size % group_size == 0,
              "hidden_size must be divisible by group_size");

  const c10::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  // One warp per group; vllm::kWarpsPerBlock groups packed per 128-thread
  // block.
  dim3 grid(num_tokens,
            (num_groups + vllm::kWarpsPerBlock - 1) / vllm::kWarpsPerBlock);
  dim3 block(vllm::kWarpsPerBlock * 32);

  float const* scale_ub_ptr =
      scale_ub.has_value() ? scale_ub->const_data_ptr<float>() : nullptr;

  AT_DISPATCH_SWITCH(
      input.scalar_type(), "silu_and_mul_per_block_quant",
      AT_DISPATCH_CASE(at::ScalarType::Half, [&] {
        using scalar_in_t = at::Half;
        DISPATCH_GROUP_SIZE(group_size, gs, [&] {
          DISPATCH_BOOL(is_scale_transposed, transpose_scale, [&] {
            if (out.scalar_type() == at::ScalarType::Char) {
              vllm::silu_and_mul_per_block_quant_kernel<
                  scalar_in_t, int8_t, transpose_scale, gs>
                  <<<grid, block, 0, stream>>>(
                      out.mutable_data_ptr<int8_t>(),
                      scales.mutable_data_ptr<float>(),
                      input.const_data_ptr<scalar_in_t>(), scale_ub_ptr,
                      hidden_size);
            } else {
              vllm::silu_and_mul_per_block_quant_kernel<
                  scalar_in_t, c10::Float8_e4m3fn, transpose_scale, gs>
                  <<<grid, block, 0, stream>>>(
                      out.mutable_data_ptr<c10::Float8_e4m3fn>(),
                      scales.mutable_data_ptr<float>(),
                      input.const_data_ptr<scalar_in_t>(), scale_ub_ptr,
                      hidden_size);
            }
          });
        });
      })
      AT_DISPATCH_CASE(at::ScalarType::BFloat16, [&] {
        using scalar_in_t = at::BFloat16;
        DISPATCH_GROUP_SIZE(group_size, gs, [&] {
          DISPATCH_BOOL(is_scale_transposed, transpose_scale, [&] {
            if (out.scalar_type() == at::ScalarType::Char) {
              vllm::silu_and_mul_per_block_quant_kernel<
                  scalar_in_t, int8_t, transpose_scale, gs>
                  <<<grid, block, 0, stream>>>(
                      out.mutable_data_ptr<int8_t>(),
                      scales.mutable_data_ptr<float>(),
                      input.const_data_ptr<scalar_in_t>(), scale_ub_ptr,
                      hidden_size);
            } else {
              vllm::silu_and_mul_per_block_quant_kernel<
                  scalar_in_t, c10::Float8_e4m3fn, transpose_scale, gs>
                  <<<grid, block, 0, stream>>>(
                      out.mutable_data_ptr<c10::Float8_e4m3fn>(),
                      scales.mutable_data_ptr<float>(),
                      input.const_data_ptr<scalar_in_t>(), scale_ub_ptr,
                      hidden_size);
            }
          });
        });
      }));
}
"""

_CPP_SRC = r"""
void silu_and_mul_per_block_quant(at::Tensor& out, at::Tensor const& input,
                                  at::Tensor& scales, int64_t group_size,
                                  std::optional<at::Tensor> scale_ub,
                                  bool is_scale_transposed);
"""

_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="silu_mul_block_quant_warp_per_group",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["silu_and_mul_per_block_quant"],
            extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
            verbose=False,
        )
    return _MODULE


def optimized_impl(*, x, group_size, quant_dtype, is_scale_transposed):
    num_tokens = x.shape[0]
    hidden_size = x.shape[-1] // 2
    num_groups = hidden_size // group_size

    out = torch.empty((num_tokens, hidden_size), device=x.device, dtype=quant_dtype)
    if is_scale_transposed:
        scales = torch.empty(
            (num_groups, num_tokens), device=x.device, dtype=torch.float32
        )
    else:
        scales = torch.empty(
            (num_tokens, num_groups), device=x.device, dtype=torch.float32
        )

    _module().silu_and_mul_per_block_quant(
        out, x, scales, group_size, None, is_scale_transposed
    )
    return out, scales
