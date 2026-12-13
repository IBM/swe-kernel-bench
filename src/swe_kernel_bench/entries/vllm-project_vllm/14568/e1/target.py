# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

# Fused MoE unpermute + topk reduction ("finalizeMoeRouting"): one CUDA block per
# original token, 128-bit vectorized loads of the k permuted rows, float
# accumulation of the routing-weight-scaled contributions.
import os

import torch
from torch.utils.cpp_extension import load_inline


def _cutlass_include_dirs():
    dirs = []
    try:
        import cutlass_library  # provided by the nvidia-cutlass wheel
        root = os.path.dirname(os.path.abspath(cutlass_library.__file__))
        for cand in (
                os.path.join(root, "source", "include"),
                os.path.join(os.path.dirname(root), "include"),
        ):
            if os.path.isdir(os.path.join(cand, "cutlass")):
                dirs.append(cand)
    except ImportError:
        pass
    try:
        import cutlass
        root = os.path.dirname(os.path.dirname(
            os.path.abspath(cutlass.__file__)))
        for cand in (
                os.path.join(root, "cutlass_library", "source", "include"),
                os.path.join(root, "include"),
        ):
            if os.path.isdir(os.path.join(cand, "cutlass")):
                dirs.append(cand)
    except ImportError:
        pass
    return sorted(set(dirs))


_CUDA_SRC = r"""
#include <c10/core/ScalarType.h>
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include "cutlass/numeric_size.h"
#include "cutlass/array.h"

template <typename T>
inline T* get_ptr(torch::Tensor& t) {
  return reinterpret_cast<T*>(t.data_ptr());
}

template <typename T>
inline const T* get_ptr(const torch::Tensor& t) {
  return reinterpret_cast<const T*>(t.data_ptr());
}

template <class T, class U>
__host__ __device__ constexpr static U arrayConvert(T const& input) {
  using Type = typename U::Element;
  static_assert(T::kElements == U::kElements);
  U u;
#pragma unroll
  for (int i = 0; i < U::kElements; i++) {
    u[i] = static_cast<Type>(input[i]);
  }
  return u;
}

// Final kernel to unpermute and scale
// This kernel unpermutes the original data, does the k-way reduction and
// performs the final skip connection.
template <typename T, typename OutputType, bool CHECK_SKIPPED>
__global__ void finalizeMoeRoutingKernel(
    T const* expanded_permuted_rows, OutputType* reduced_unpermuted_output,
    float const* scales, int const* expanded_source_row_to_expanded_dest_row,
    int const* expert_for_source_row, int64_t const orig_cols, int64_t const k,
    int64_t const* num_valid_ptr) {
  assert(orig_cols % 4 == 0);
  int64_t const original_row = blockIdx.x;
  int64_t const num_rows = gridDim.x;
  auto const offset = original_row * orig_cols;
  OutputType* reduced_row_ptr = reduced_unpermuted_output + offset;
  int64_t const num_valid = *num_valid_ptr;

  // Load 128-bits per thread, according to the smallest data type we read/write
  constexpr int64_t FINALIZE_ELEM_PER_THREAD =
      128 / std::min(cutlass::sizeof_bits<OutputType>::value,
                     cutlass::sizeof_bits<T>::value);

  int64_t const start_offset = threadIdx.x;
  int64_t const stride = blockDim.x;
  int64_t const num_elems_in_col = orig_cols / FINALIZE_ELEM_PER_THREAD;

  using InputElem = cutlass::Array<T, FINALIZE_ELEM_PER_THREAD>;
  using OutputElem = cutlass::Array<OutputType, FINALIZE_ELEM_PER_THREAD>;
  using ComputeElem = cutlass::Array<float, FINALIZE_ELEM_PER_THREAD>;
  auto const* expanded_permuted_rows_v =
      reinterpret_cast<InputElem const*>(expanded_permuted_rows);
  auto* reduced_row_ptr_v = reinterpret_cast<OutputElem*>(reduced_row_ptr);

#pragma unroll
  for (int elem_index = start_offset; elem_index < num_elems_in_col;
       elem_index += stride) {
    ComputeElem thread_output;
    thread_output.fill(0);
    float row_rescale{0.f};
    for (int k_idx = 0; k_idx < k; ++k_idx) {
      int64_t const expanded_original_row = original_row + k_idx * num_rows;
      int64_t const expanded_permuted_row =
          expanded_source_row_to_expanded_dest_row[expanded_original_row];

      int64_t const k_offset = original_row * k + k_idx;
      float const row_scale = scales[k_offset];

      // Check after row_rescale has accumulated
      if (CHECK_SKIPPED && expanded_permuted_row >= num_valid) {
        continue;
      }

      auto const* expanded_permuted_rows_row_ptr =
          expanded_permuted_rows_v + expanded_permuted_row * num_elems_in_col;

      int64_t const expert_idx = expert_for_source_row[k_offset];

      ComputeElem expert_result = arrayConvert<InputElem, ComputeElem>(
          expanded_permuted_rows_row_ptr[elem_index]);
      thread_output = thread_output + row_scale * (expert_result);
    }

    OutputElem output_elem =
        arrayConvert<ComputeElem, OutputElem>(thread_output);
    reduced_row_ptr_v[elem_index] = output_elem;
  }
}

template <class T, class OutputType>
void finalizeMoeRoutingKernelLauncher(
    T const* expanded_permuted_rows, OutputType* reduced_unpermuted_output,
    float const* scales, int const* expanded_source_row_to_expanded_dest_row,
    int const* expert_for_source_row, int64_t const num_rows,
    int64_t const cols, int64_t const k, int64_t const* num_valid_ptr,
    cudaStream_t stream) {
  int64_t const blocks = num_rows;
  int64_t const threads = 256;
  bool const check_finished = num_valid_ptr != nullptr;
  using FuncPtr = decltype(&finalizeMoeRoutingKernel<T, OutputType, false>);
  FuncPtr func_map[2] = {&finalizeMoeRoutingKernel<T, OutputType, false>,
                         &finalizeMoeRoutingKernel<T, OutputType, true>};
  auto* const kernel = func_map[check_finished];
  kernel<<<blocks, threads, 0, stream>>>(
      expanded_permuted_rows, reduced_unpermuted_output, scales,
      expanded_source_row_to_expanded_dest_row, expert_for_source_row, cols, k,
      num_valid_ptr);
}

void moe_unpermute(
    const torch::Tensor& permuted_hidden_states,     // [n_token * topk, hidden]
    const torch::Tensor& topk_weights,               //[n_token, topk]
    const torch::Tensor& topk_ids,                   // [n_token, topk]
    const torch::Tensor& src_row_id2dst_row_id_map,  // [n_token, topk]
    const torch::Tensor& expert_first_token_offset,  // [n_local_expert+1]
    int64_t n_expert, int64_t n_local_expert, int64_t topk,
    torch::Tensor& hidden_states  // [n_token, hidden]
) {
  TORCH_CHECK(src_row_id2dst_row_id_map.sizes() == topk_ids.sizes(),
              "topk_ids shape must be same as src_row_id2dst_row_id_map");
  TORCH_CHECK(topk_ids.scalar_type() == at::ScalarType::Int,
              "topk_ids must be int32");
  TORCH_CHECK(
      permuted_hidden_states.scalar_type() == hidden_states.scalar_type(),
      "topk_ids dtype must be same as src_row_id2dst_row_id_map");
  auto n_token = hidden_states.size(0);
  auto n_hidden = hidden_states.size(1);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int64_t* valid_ptr =
      get_ptr<int64_t>(expert_first_token_offset) + n_local_expert;
  switch (hidden_states.scalar_type()) {
    case at::ScalarType::Float: {
      finalizeMoeRoutingKernelLauncher<float, float>(
          get_ptr<float>(permuted_hidden_states), get_ptr<float>(hidden_states),
          get_ptr<float>(topk_weights), get_ptr<int>(src_row_id2dst_row_id_map),
          get_ptr<int>(topk_ids), n_token, n_hidden, topk, valid_ptr, stream);
      break;
    }
    case at::ScalarType::Half: {
      finalizeMoeRoutingKernelLauncher<half, half>(
          get_ptr<half>(permuted_hidden_states), get_ptr<half>(hidden_states),
          get_ptr<float>(topk_weights), get_ptr<int>(src_row_id2dst_row_id_map),
          get_ptr<int>(topk_ids), n_token, n_hidden, topk, valid_ptr, stream);
      break;
    }
    case at::ScalarType::BFloat16: {
      finalizeMoeRoutingKernelLauncher<__nv_bfloat16, __nv_bfloat16>(
          get_ptr<__nv_bfloat16>(permuted_hidden_states),
          get_ptr<__nv_bfloat16>(hidden_states), get_ptr<float>(topk_weights),
          get_ptr<int>(src_row_id2dst_row_id_map), get_ptr<int>(topk_ids),
          n_token, n_hidden, topk, valid_ptr, stream);
      break;
    }
    default:
      TORCH_CHECK(false, "[moe permute]data type dispatch fail!");
  }
}
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = load_inline(
            name="moe_unpermute_ext",
            cpp_sources=[
                "void moe_unpermute(const torch::Tensor& permuted_hidden_states,"
                " const torch::Tensor& topk_weights,"
                " const torch::Tensor& topk_ids,"
                " const torch::Tensor& src_row_id2dst_row_id_map,"
                " const torch::Tensor& expert_first_token_offset,"
                " int64_t n_expert, int64_t n_local_expert, int64_t topk,"
                " torch::Tensor& hidden_states);"
            ],
            cuda_sources=[_CUDA_SRC],
            functions=["moe_unpermute"],
            extra_include_paths=_cutlass_include_dirs(),
            extra_cuda_cflags=[
                "-O3",
                "--expt-relaxed-constexpr",
                # vllm's own build does not define these, and the cutlass
                # Array<half/bfloat16> element conversions need them enabled.
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT162_OPERATORS__",
                "-diag-suppress=177",
            ],
            verbose=False,
        )
    return _module


def optimized_impl(*, permuted_hidden_states, topk_weights, topk_ids,
                   src_row_id2dst_row_id_map, expert_first_token_offset,
                   inv_perm, topk, n_expert, n_local_expert):
    n_token, n_hidden = topk_weights.shape[0], permuted_hidden_states.shape[-1]
    assert (n_hidden * permuted_hidden_states.element_size()
            ) % 16 == 0, "unpermue kernel need hidden dim align to 16B"
    hidden_states = torch.empty((n_token, n_hidden),
                                dtype=permuted_hidden_states.dtype,
                                device=permuted_hidden_states.device)
    _get_module().moe_unpermute(permuted_hidden_states, topk_weights, topk_ids,
                                src_row_id2dst_row_id_map,
                                expert_first_token_offset, n_expert,
                                n_local_expert, topk, hidden_states)
    return hidden_states
