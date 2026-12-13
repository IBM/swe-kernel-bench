# Upstream legal notices.
# Copyright (c) 2022-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""GeGLU backward with FP8 cast and transposed outputs."""

import torch
from torch.utils.cpp_extension import load_inline

_COMMON = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <cstdint>
#include <algorithm>
#include <type_traits>
#include <vector>

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>

#define DIVUP(x, y) (((x) + ((y)-1)) / (y))

constexpr uint32_t THREADS_PER_WARP = 32;

namespace transformer_engine {

using fp32 = float;

struct uint16 { uint4 u; uint4 v; uint4 s; uint4 t; };
struct uint8 { uint4 u; uint4 v; };

template<int BYTES> struct BytesToType {};
template<> struct BytesToType<64> { using Type = uint16; };
template<> struct BytesToType<32> { using Type = uint8; };
template<> struct BytesToType<16> { using Type = uint4; };
template<> struct BytesToType<8>  { using Type = uint64_t; };
template<> struct BytesToType<4>  { using Type = uint32_t; };
template<> struct BytesToType<2>  { using Type = uint16_t; };
template<> struct BytesToType<1>  { using Type = uint8_t; };

template<typename Elt_type, uint32_t NUM_ELT>
struct Vec {
    enum { BYTES = NUM_ELT * sizeof(Elt_type) };

    using Vec_type = typename BytesToType<BYTES>::Type;
    using type = Elt_type;

    using Alias_type = union {
        Vec_type vec;
        Elt_type elt[NUM_ELT];
    };

    Alias_type data;

    inline __device__ void load_from(const void *base_ptr, size_t idx = 0) {
        this->data.vec = static_cast<const Vec_type *>(base_ptr)[idx];
    }

    inline __device__ void store_to(void *base_ptr, size_t idx = 0) const {
        static_cast<Vec_type *>(base_ptr)[idx] = this->data.vec;
    }

    inline __device__ void clear() {
        #pragma unroll
        for ( int it = 0; it < NUM_ELT; it++ ) {
            this->data.elt[it] = Elt_type(0.f);
        }
    }
};

template <int num_elems>
__device__ __forceinline__ float warp_reduce_max(const float m) {
    float tmp = m;
#pragma unroll
    for (int delta = num_elems/2; delta > 0; delta /= 2) {
        const float other_m = __shfl_down_sync(0xFFFFFFFF, tmp, delta);
        __builtin_assume(tmp >= 0);
        __builtin_assume(other_m >= 0);
        tmp = fmaxf(tmp, other_m);
    }
    return tmp;
}

template <int num_warps, typename compute_t>
__device__ __forceinline__ compute_t reduce_max(const compute_t m, const int warpid) {
    __shared__ float staging[num_warps];
    constexpr int warp_size = 32;
    const float my_max = m;
    const float my_warp_max = warp_reduce_max<warp_size>(my_max);
    if (threadIdx.x % 32 == 0) {
        staging[warpid] = my_warp_max;
    }
    __syncthreads();
    compute_t result = 0;
    if (warpid == 0) {
        const float my_max = threadIdx.x < num_warps ? staging[threadIdx.x] : 0;
        result = warp_reduce_max<num_warps>(my_max);
    }
    return result;
}

__device__ __forceinline__ void atomicMaxFloat(float * addr, const float value) {
    atomicMax(reinterpret_cast<int *>(addr), __float_as_int(value));
}

template <typename T>
__device__ __forceinline__ void reciprocal(T * value_inv, const T value) {
    *value_inv = 1 / value;
}

template <typename OType, typename IType>
__device__ inline OType gelu(const IType val) {
    const float cval = val;
    return cval * (0.5F + 0.5F * tanhf(cval * (0.79788456F + 0.03567741F * cval * cval)));
}

template <typename OType, typename IType>
__device__ inline OType dgelu(const IType val) {
    const float cval = val;
    const float tanh_out = tanhf(0.79788456f * cval * (1.f + 0.044715f * cval * cval));
    return 0.5f * cval * ((1.f - tanh_out * tanh_out) *
                          (0.79788456f + 0.1070322243f * cval * cval)) +
           0.5f * (1.f + tanh_out);
}

}  // namespace transformer_engine
"""

# Elementwise gated-activation backward: writes the [num_rows, 2 * row_length]
# gradient of the GeGLU into a separate tensor.
_DGEGLU = r"""
namespace transformer_engine {

constexpr size_t unary_kernel_threads = 512;

template <int nvec, bool aligned,
          typename ComputeType,
          typename InputType,
          typename OutputType,
          ComputeType (*ActOP)(ComputeType),
          ComputeType (*DActOP)(ComputeType)>
__launch_bounds__(unary_kernel_threads)
__global__ void dgated_act_kernel(const InputType *grad,
                                  const InputType *input,
                                  OutputType *output,
                                  const size_t m,
                                  const size_t n) {
  const size_t nvec_n = n / nvec;
  const size_t tot = m * nvec_n;
  using IVec = Vec<InputType, nvec>;
  using OVec = Vec<OutputType, nvec>;

  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
       tid < tot;
       tid += gridDim.x * blockDim.x) {
    const size_t row = tid / nvec_n;
    const size_t col = tid % nvec_n;

    IVec grad_in, gelu_in, gate_in;
    grad_in.load_from(grad, row * nvec_n + col);
    gelu_in.load_from(input, row * 2 * nvec_n + col);
    gate_in.load_from(input, row * 2 * nvec_n + nvec_n + col);

    OVec out_dgelu, out_dgate;
#pragma unroll
    for (int i = 0; i < nvec; ++i) {
      const ComputeType grad_elt = static_cast<ComputeType>(grad_in.data.elt[i]);
      const ComputeType gelu_elt = static_cast<ComputeType>(gelu_in.data.elt[i]);
      const ComputeType gate_elt = static_cast<ComputeType>(gate_in.data.elt[i]);

      out_dgelu.data.elt[i] =
          static_cast<OutputType>(DActOP(gelu_elt) * grad_elt * gate_elt);
      out_dgate.data.elt[i] =
          static_cast<OutputType>(grad_elt * ActOP(gelu_elt));
    }
    out_dgelu.store_to(output, row * 2 * nvec_n + col);
    out_dgate.store_to(output, row * 2 * nvec_n + nvec_n + col);
  }
}

template <int nvec, typename ComputeType,
          ComputeType (*ActOP)(ComputeType),
          ComputeType (*DActOP)(ComputeType),
          typename InputType, typename OutputType>
void DGatedActivationKernelLauncher(const InputType *grad,
                                    const InputType *input,
                                    OutputType *output,
                                    const size_t m,
                                    const size_t n,
                                    cudaStream_t stream) {
  if (m != 0 && n != 0) {
    size_t num_aligned_elements = (m * n) / nvec;
    constexpr size_t threads = unary_kernel_threads;
    size_t num_blocks = DIVUP(num_aligned_elements, threads);
    constexpr size_t max_blocks = 65535;
    num_blocks = std::min(num_blocks, max_blocks);

    dgated_act_kernel<nvec, true, ComputeType, InputType, OutputType, ActOP, DActOP>
        <<<num_blocks, threads, 0, stream>>>(grad, input, output, m, n);
  }
}

__device__ inline fp32 gelu_op(fp32 value) { return gelu<fp32, fp32>(value); }
__device__ inline fp32 dgelu_op(fp32 value) { return dgelu<fp32, fp32>(value); }

}  // namespace transformer_engine
"""

# Pre-existing cast + transpose kernel, run on the gradient tensor produced above.
_CAST_TRANSPOSE = r"""
namespace transformer_engine {

template <bool full_tile, int nvec_in, int nvec_out, typename IVec, typename OVec, typename CType>
inline __device__ void cast_and_transpose_regs(const IVec (&in)[nvec_out],
                                               OVec (&out_trans)[nvec_in],
                                               typename OVec::type *output_cast_tile,
                                               const size_t current_place,
                                               const size_t stride,
                                               CType &max,  // NOLINT(*)
                                               const CType scale,
                                               const bool valid_store) {
    using T = typename OVec::type;
    using OVecC = Vec<T, nvec_in>;
#pragma unroll
    for (unsigned int i = 0; i < nvec_out; ++i) {
        OVecC out_cast;
#pragma unroll
        for (unsigned int j = 0; j < nvec_in; ++j) {
            const CType tmp = static_cast<CType>(in[i].data.elt[j]);
            const T elt_o = T(scale * tmp);

            out_cast.data.elt[j]     = elt_o;
            out_trans[j].data.elt[i] = elt_o;  // thread tile transpose

            __builtin_assume(max >= 0);
            max = fmaxf(fabsf(tmp), max);
        }
        if (full_tile || valid_store) {
          out_cast.store_to(output_cast_tile, current_place + stride * i);
        }
    }
}

// STUFF TO TUNE
constexpr unsigned int n_warps_per_tile = 4;
constexpr int desired_load_size = 8;
constexpr int desired_store_size = 8;

constexpr unsigned int max_threads_per_block = 256;
static_assert(n_warps_per_tile * THREADS_PER_WARP <= max_threads_per_block);
constexpr unsigned int cast_transpose_num_threads = n_warps_per_tile * THREADS_PER_WARP;

template <int nvec_in, int nvec_out, typename CType, typename IType, typename OType>
__global__ void
__launch_bounds__(cast_transpose_num_threads)
cast_transpose_kernel(const IType * const input,
                      OType * const output_c,
                      OType * const output_t,
                      const CType * const scale_ptr,
                      CType * const amax,
                      CType * const scale_inv,
                      const size_t row_length,
                      const size_t num_rows,
                      const size_t num_tiles) {
  using IVec = Vec<IType, nvec_in>;
  using OVec = Vec<OType, nvec_out>;

  extern __shared__ char scratch[];

  const int warp_id = threadIdx.x / THREADS_PER_WARP;
  const int my_id_in_warp = threadIdx.x % THREADS_PER_WARP;
  const size_t num_tiles_x = row_length / (nvec_in * THREADS_PER_WARP);
  const size_t tile_id = blockIdx.x * blockDim.x / (THREADS_PER_WARP * n_warps_per_tile) +
                         warp_id / n_warps_per_tile;
  if (tile_id >= num_tiles) return;
  const size_t tile_id_x = tile_id % num_tiles_x;
  const size_t tile_id_y = tile_id / num_tiles_x;

  const IType * const my_input_tile = input + (tile_id_x * nvec_in +
                                               tile_id_y * row_length * nvec_out) *
                                              THREADS_PER_WARP;
  OType * const my_output_c_tile = output_c + (tile_id_x * nvec_in +
                                               tile_id_y * row_length * nvec_out) *
                                              THREADS_PER_WARP;
  OType * const my_output_t_tile = output_t + (tile_id_y * nvec_out +
                                               tile_id_x * num_rows * nvec_in) *
                                              THREADS_PER_WARP;
  OVec * const my_scratch = reinterpret_cast<OVec*>(scratch) +
                            (my_id_in_warp + warp_id / n_warps_per_tile * THREADS_PER_WARP) *
                            (THREADS_PER_WARP + 1);

  IVec in[2][nvec_out];
  const unsigned int warp_id_in_tile = warp_id % n_warps_per_tile;
  constexpr unsigned int n_iterations = THREADS_PER_WARP / n_warps_per_tile;
  OVec out_space[n_iterations][nvec_in];

  const size_t stride = row_length / nvec_in;
  const size_t output_stride = num_rows / nvec_out;
  size_t current_stride = warp_id_in_tile * n_iterations * nvec_out * stride;
  unsigned int my_place = (my_id_in_warp + THREADS_PER_WARP -
                           warp_id_in_tile * n_iterations) %
                         THREADS_PER_WARP;
  CType max = 0;
  const CType scale = scale_ptr != nullptr ? *scale_ptr : 1;
#pragma unroll
  for (unsigned int i = 0; i < nvec_out; ++i) {
    in[0][i].load_from(my_input_tile, current_stride + my_place + stride * i);
  }
#pragma unroll
  for (unsigned int i = 0; i < n_iterations; ++i) {
    const size_t current_place = current_stride + my_place;
    const unsigned int my_place_in = (my_place + THREADS_PER_WARP - 1) % THREADS_PER_WARP;
    const unsigned int current_in = (i + 1) % 2;
    if (i < n_iterations - 1) {
#pragma unroll
      for (unsigned int j = 0; j < nvec_out; ++j) {
        in[current_in][j].load_from(my_input_tile,
                                    current_stride + my_place_in + stride * (nvec_out + j));
      }
    }
    OVec out_trans[nvec_in];  // NOLINT(*)
    cast_and_transpose_regs<true>(in[current_in ^ 1], out_trans, my_output_c_tile,
                                  current_place, stride, max, scale, true);
#pragma unroll
    for (unsigned int j = 0; j < nvec_in; ++j) {
      out_space[i][j].data.vec = out_trans[j].data.vec;
    }
    my_place = (my_place + THREADS_PER_WARP - 1) % THREADS_PER_WARP;
    current_stride += nvec_out * stride;
  }

  for (unsigned int i = 0; i < nvec_in; ++i) {
#pragma unroll
    for (unsigned int j = 0; j < n_iterations; ++j) {
      my_scratch[(my_id_in_warp + THREADS_PER_WARP -
                  j - warp_id_in_tile * n_iterations) % THREADS_PER_WARP] = out_space[j][i];
    }
    __syncthreads();
    my_place = (my_id_in_warp + THREADS_PER_WARP - warp_id_in_tile * n_iterations) %
               THREADS_PER_WARP;
    current_stride = i * output_stride +
                     warp_id_in_tile * n_iterations * output_stride * nvec_in;
    for (unsigned int j = 0; j < n_iterations; ++j) {
      my_scratch[j + warp_id_in_tile * n_iterations].store_to(my_output_t_tile,
                                                              current_stride + my_place);
      my_place = (my_place + THREADS_PER_WARP - 1) % THREADS_PER_WARP;
      current_stride += output_stride * nvec_in;
    }
    __syncthreads();
  }

  /* warp tile amax reduce*/
  max = reduce_max<cast_transpose_num_threads / THREADS_PER_WARP>(max, warp_id);

  if (threadIdx.x == 0) {
    static_assert(std::is_same<CType, float>::value);
    if (amax != nullptr) atomicMaxFloat(amax, max);
    if (scale_inv != nullptr) reciprocal<float>(scale_inv, scale);
  }
}

template <int nvec_in, int nvec_out, typename CType, typename IType, typename OType>
__global__ void
__launch_bounds__(cast_transpose_num_threads)
cast_transpose_kernel_notaligned(const IType * const input,
                                 OType * const output_c,
                                 OType * const output_t,
                                 const CType * const scale_ptr,
                                 CType * const amax,
                                 CType * const scale_inv,
                                 const size_t row_length,
                                 const size_t num_rows,
                                 const size_t num_tiles) {
  using IVec = Vec<IType, nvec_in>;
  using OVec = Vec<OType, nvec_out>;

  extern __shared__ char scratch[];

  const int warp_id = threadIdx.x / THREADS_PER_WARP;
  const int my_id_in_warp = threadIdx.x % THREADS_PER_WARP;
  const size_t num_tiles_x = (row_length + nvec_in * THREADS_PER_WARP - 1) /
                             (nvec_in * THREADS_PER_WARP);
  const size_t tile_id = blockIdx.x * blockDim.x / (THREADS_PER_WARP * n_warps_per_tile) +
                         warp_id / n_warps_per_tile;
  if (tile_id >= num_tiles) return;
  const size_t tile_id_x = tile_id % num_tiles_x;
  const size_t tile_id_y = tile_id / num_tiles_x;

  const IType * const my_input_tile = input + (tile_id_x * nvec_in +
                                               tile_id_y * row_length * nvec_out) *
                                              THREADS_PER_WARP;
  OType * const my_output_c_tile = output_c + (tile_id_x * nvec_in +
                                               tile_id_y * row_length * nvec_out) *
                                              THREADS_PER_WARP;
  OType * const my_output_t_tile = output_t + (tile_id_y * nvec_out +
                                               tile_id_x * num_rows * nvec_in) *
                                              THREADS_PER_WARP;
  const size_t stride = row_length / nvec_in;
  const size_t output_stride = num_rows / nvec_out;
  const size_t row_length_rest = stride - tile_id_x * THREADS_PER_WARP;
  const size_t row_height_rest = output_stride - tile_id_y * THREADS_PER_WARP;
  const unsigned int tile_length = row_length_rest > THREADS_PER_WARP ? THREADS_PER_WARP
                                                                      : row_length_rest;
  const unsigned int tile_height = row_height_rest > THREADS_PER_WARP ? THREADS_PER_WARP
                                                                      : row_height_rest;

  OVec * const my_scratch = reinterpret_cast<OVec*>(scratch) +
                            (my_id_in_warp + warp_id / n_warps_per_tile * THREADS_PER_WARP) *
                            (THREADS_PER_WARP + 1);

  IVec in[2][nvec_out];
  const unsigned int warp_id_in_tile = warp_id % n_warps_per_tile;
  constexpr unsigned int n_iterations = THREADS_PER_WARP / n_warps_per_tile;
  OVec out_space[n_iterations][nvec_in];

  size_t current_stride = warp_id_in_tile * n_iterations * nvec_out * stride;
  unsigned int my_place = (my_id_in_warp + THREADS_PER_WARP -
                           warp_id_in_tile * n_iterations) %
                          THREADS_PER_WARP;
  CType max = 0;
  const CType scale = scale_ptr != nullptr ? *scale_ptr : 1;
  {
    const bool valid_load = my_place < tile_length &&
                            warp_id_in_tile * n_iterations < tile_height;
#pragma unroll
    for (unsigned int i = 0; i < nvec_out; ++i) {
      if (valid_load) {
        in[0][i].load_from(my_input_tile, current_stride + my_place + stride * i);
      } else {
        in[0][i].clear();
      }
    }
  }
#pragma unroll
  for (unsigned int i = 0; i < n_iterations; ++i) {
    const size_t current_place = current_stride + my_place;
    const unsigned int my_place_in = (my_place + THREADS_PER_WARP - 1) % THREADS_PER_WARP;
    const unsigned int current_in = (i + 1) % 2;
    if (i < n_iterations - 1) {
      const bool valid_load = my_place_in < tile_length &&
                              warp_id_in_tile * n_iterations + i + 1 < tile_height;
#pragma unroll
        for (unsigned int j = 0; j < nvec_out; ++j) {
          if (valid_load) {
            in[current_in][j].load_from(my_input_tile,
                                        current_stride + my_place_in + stride * (nvec_out + j));
          } else {
            in[current_in][j].clear();
          }
        }
    }
    OVec out_trans[nvec_in];  // NOLINT(*)
    const bool valid_store = my_place < tile_length &&
                             warp_id_in_tile * n_iterations + i < tile_height;
    cast_and_transpose_regs<false>(in[current_in ^ 1], out_trans, my_output_c_tile,
                                   current_place, stride, max, scale, valid_store);
#pragma unroll
    for (unsigned int j = 0; j < nvec_in; ++j) {
      out_space[i][j].data.vec = out_trans[j].data.vec;
    }
    my_place = (my_place + THREADS_PER_WARP - 1) % THREADS_PER_WARP;
    current_stride += nvec_out * stride;
  }

  for (unsigned int i = 0; i < nvec_in; ++i) {
#pragma unroll
    for (unsigned int j = 0; j < n_iterations; ++j) {
        my_scratch[(my_id_in_warp + THREADS_PER_WARP -
                    j - warp_id_in_tile * n_iterations) % THREADS_PER_WARP] = out_space[j][i];
    }
    __syncthreads();
    my_place = (my_id_in_warp + THREADS_PER_WARP - warp_id_in_tile * n_iterations) %
               THREADS_PER_WARP;
    current_stride = i * output_stride +
                     warp_id_in_tile * n_iterations * output_stride * nvec_in;
    for (unsigned int j = 0; warp_id_in_tile * n_iterations + j < tile_length; ++j) {
      const bool valid_store = my_place < tile_height;
      if (valid_store) {
        my_scratch[j + warp_id_in_tile * n_iterations].store_to(my_output_t_tile,
                                                                current_stride + my_place);
      }
      my_place = (my_place + THREADS_PER_WARP - 1) % THREADS_PER_WARP;
      current_stride += output_stride * nvec_in;
    }
    __syncthreads();
  }

  /* warp tile amax reduce*/
  max = reduce_max<cast_transpose_num_threads / THREADS_PER_WARP>(max, warp_id);

  if (threadIdx.x == 0) {
    static_assert(std::is_same<CType, float>::value);
    if (amax != nullptr) atomicMaxFloat(amax, max);
    if (scale_inv != nullptr) reciprocal<float>(scale_inv, scale);
  }
}

template <typename InputType, typename OutputType>
void cast_transpose_impl(const void *input_dptr,
                         void *cast_output_dptr,
                         void *transposed_output_dptr,
                         const float *scale_dptr,
                         float *amax_dptr,
                         float *scale_inv_dptr,
                         const size_t row_length,
                         const size_t num_rows,
                         cudaStream_t stream) {
  constexpr int itype_size = sizeof(InputType);
  constexpr int otype_size = sizeof(OutputType);
  constexpr int nvec_in = desired_load_size / itype_size;
  constexpr int nvec_out = desired_store_size / otype_size;

  TORCH_CHECK(row_length % nvec_in  == 0, "Unsupported shape.");
  TORCH_CHECK(num_rows   % nvec_out == 0, "Unsupported shape.");

  const size_t n_tiles = DIVUP(row_length, static_cast<size_t>(nvec_in * THREADS_PER_WARP)) *
                         DIVUP(num_rows, static_cast<size_t>(nvec_out * THREADS_PER_WARP));
  const size_t n_warps_per_block = cast_transpose_num_threads / THREADS_PER_WARP;
  const size_t n_blocks = DIVUP(n_tiles * n_warps_per_tile, n_warps_per_block);

  const bool full_tile = row_length % (nvec_in * THREADS_PER_WARP) == 0 &&
                         num_rows % (nvec_out * THREADS_PER_WARP) == 0;

  if (full_tile) {
    cudaFuncSetAttribute(cast_transpose_kernel<nvec_in, nvec_out, fp32,
                                               InputType, OutputType>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         100);
    cast_transpose_kernel<nvec_in, nvec_out, fp32, InputType, OutputType>
        <<<n_blocks,
           cast_transpose_num_threads,
           cast_transpose_num_threads / n_warps_per_tile *
           (THREADS_PER_WARP + 1) * sizeof(Vec<OutputType, nvec_out>),
           stream>>>(
            reinterpret_cast<const InputType *>(input_dptr),
            reinterpret_cast<OutputType *>(cast_output_dptr),
            reinterpret_cast<OutputType *>(transposed_output_dptr),
            scale_dptr, amax_dptr, scale_inv_dptr,
            row_length, num_rows, n_tiles);
  } else {
    cudaFuncSetAttribute(cast_transpose_kernel_notaligned<nvec_in, nvec_out, fp32,
                                                          InputType, OutputType>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         100);
    cast_transpose_kernel_notaligned<nvec_in, nvec_out, fp32, InputType, OutputType>
        <<<n_blocks,
           cast_transpose_num_threads,
           cast_transpose_num_threads / n_warps_per_tile *
           (THREADS_PER_WARP + 1) * sizeof(Vec<OutputType, nvec_out>),
           stream>>>(
            reinterpret_cast<const InputType *>(input_dptr),
            reinterpret_cast<OutputType *>(cast_output_dptr),
            reinterpret_cast<OutputType *>(transposed_output_dptr),
            scale_dptr, amax_dptr, scale_inv_dptr,
            row_length, num_rows, n_tiles);
  }
}

}  // namespace transformer_engine
"""

_ENTRY = r"""
#define DISPATCH_ITYPE(ITYPE, ...)                                        \
  if (ITYPE == at::kBFloat16) {                                           \
    using InputType = __nv_bfloat16; __VA_ARGS__                          \
  } else if (ITYPE == at::kHalf) {                                        \
    using InputType = __half; __VA_ARGS__                                 \
  } else if (ITYPE == at::kFloat) {                                       \
    using InputType = float; __VA_ARGS__                                  \
  } else {                                                                \
    TORCH_CHECK(false, "Unsupported input dtype.");                       \
  }

#define DISPATCH_OTYPE(OTYPE, ...)                                        \
  if (OTYPE == at::kFloat8_e4m3fn) {                                      \
    using OutputType = __nv_fp8_e4m3; __VA_ARGS__                         \
  } else if (OTYPE == at::kFloat8_e5m2) {                                 \
    using OutputType = __nv_fp8_e5m2; __VA_ARGS__                         \
  } else {                                                                \
    TORCH_CHECK(false, "Unsupported output dtype.");                       \
  }

void dgeglu_launch(const at::Tensor &grad,
                   const at::Tensor &geglu_input,
                   at::Tensor &dgeglu_output) {
  using namespace transformer_engine;
  const size_t m = grad.size(0);
  const size_t n = grad.size(1);
  auto stream = c10::cuda::getCurrentCUDAStream();

  DISPATCH_ITYPE(grad.scalar_type(),
    constexpr int nvec = 32 / sizeof(InputType);
    DGatedActivationKernelLauncher<nvec, fp32, gelu_op, dgelu_op, InputType, float>(
        reinterpret_cast<const InputType *>(grad.data_ptr()),
        reinterpret_cast<const InputType *>(geglu_input.data_ptr()),
        dgeglu_output.data_ptr<float>(),
        m, n, stream);
  );
}

void cast_transpose_launch(const at::Tensor &input,
                           at::Tensor &cast_output,
                           at::Tensor &transposed_output,
                           const at::Tensor &scale,
                           at::Tensor &amax,
                           at::Tensor &scale_inv) {
  using namespace transformer_engine;
  const size_t num_rows = input.size(0);
  const size_t row_length = input.size(1);
  auto stream = c10::cuda::getCurrentCUDAStream();

  DISPATCH_OTYPE(cast_output.scalar_type(),
    cast_transpose_impl<float, OutputType>(
        input.data_ptr(),
        cast_output.data_ptr(), transposed_output.data_ptr(),
        scale.data_ptr<float>(), amax.data_ptr<float>(), scale_inv.data_ptr<float>(),
        row_length, num_rows, stream);
  );
}
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="te_pr47_dgeglu_then_cast_transpose",
            cpp_sources="""
void dgeglu_launch(const at::Tensor &grad,
                   const at::Tensor &geglu_input,
                   at::Tensor &dgeglu_output);
void cast_transpose_launch(const at::Tensor &input,
                           at::Tensor &cast_output,
                           at::Tensor &transposed_output,
                           const at::Tensor &scale,
                           at::Tensor &amax,
                           at::Tensor &scale_inv);
""",
            cuda_sources=_COMMON + _DGEGLU + _CAST_TRANSPOSE + _ENTRY,
            functions=["dgeglu_launch", "cast_transpose_launch"],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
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


def source_impl(*, grad, geglu_input, scale, out_dtype):
    mod = _get_module()
    N, H = grad.shape
    cast_output = torch.empty((N, 2 * H), device=grad.device, dtype=out_dtype)
    transposed_output = torch.empty((2 * H, N), device=grad.device, dtype=out_dtype)
    amax = torch.zeros(1, device=grad.device, dtype=torch.float32)
    scale_inv = torch.zeros(1, device=grad.device, dtype=torch.float32)

    dgeglu_output = torch.empty((N, 2 * H), device=grad.device, dtype=torch.float32)
    mod.dgeglu_launch(grad, geglu_input, dgeglu_output)
    mod.cast_transpose_launch(
        dgeglu_output, cast_output, transposed_output, scale, amax, scale_inv
    )
    return cast_output, transposed_output, amax, scale_inv
