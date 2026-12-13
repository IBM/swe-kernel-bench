# Upstream legal notices.
# Copyright (c) 2025 by FlashInfer team.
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

"""Hopper+ warp-specialized selective_state_update kernel (TMA producer / consumer)."""

import os

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda/barrier>
#include <type_traits>

#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace flashinfer::mamba {

// ---------------------------------------------------------------- conversion
namespace conversion {

inline __device__ float toFloat(float f) { return f; }
inline __device__ float toFloat(__half h) { return __half2float(h); }
inline __device__ float toFloat(__nv_bfloat16 val) { return __bfloat162float(val); }

inline __device__ void convertAndStore(float* output, float input) { *output = input; }
inline __device__ void convertAndStore(__half* output, float input) {
  *output = __float2half(input);
}
inline __device__ void convertAndStore(__nv_bfloat16* output, float input) {
  *output = __float2bfloat16(input);
}

}  // namespace conversion

// ------------------------------------------------------------ TMA descriptor
namespace tma {

static inline PFN_cuTensorMapEncodeTiled_v12000 get_cuTensorMapEncodeTiled() {
  cudaDriverEntryPointQueryResult driver_status;
  void* cuTensorMapEncodeTiled_ptr = nullptr;
  cudaError_t err = cudaGetDriverEntryPointByVersion(
      "cuTensorMapEncodeTiled", &cuTensorMapEncodeTiled_ptr, 12000, cudaEnableDefault,
      &driver_status);
  TORCH_CHECK(err == cudaSuccess, "cudaGetDriverEntryPointByVersion failed");
  TORCH_CHECK(driver_status == cudaDriverEntryPointSuccess,
              "Could not get cuTensorMapEncodeTiled driver entry point");
  return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(cuTensorMapEncodeTiled_ptr);
}

template <typename Dtype>
inline CUtensorMap createTensorMap(void* matrix_ptr, uint32_t matrix_height, uint32_t matrix_width,
                                   uint32_t tile_height, uint32_t tile_width) {
  CUtensorMap tensor_map{};
  constexpr uint32_t rank = 2;

  std::array<uint64_t, rank> matrix_dim = {matrix_width, matrix_height};
  std::array<uint64_t, rank - 1> stride = {matrix_width * sizeof(Dtype)};
  std::array<uint32_t, rank> box_size = {tile_width, tile_height};
  std::array<uint32_t, rank> elem_stride = {1, 1};

  CUtensorMapDataType dtype_format;
  if constexpr (std::is_same_v<Dtype, half>) {
    dtype_format = CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  } else if constexpr (std::is_same_v<Dtype, float>) {
    dtype_format = CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
  } else if constexpr (std::is_same_v<Dtype, __nv_bfloat16>) {
    dtype_format = CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  } else {
    static_assert([]() { return false; }(), "Unsupported data type for TMA tensor map");
    return tensor_map;  // shut the compiler up
  }

  auto cuTensorMapEncodeTiled = get_cuTensorMapEncodeTiled();
  CUresult res = cuTensorMapEncodeTiled(
      &tensor_map, dtype_format, rank, matrix_ptr, matrix_dim.data(), stride.data(),
      box_size.data(), elem_stride.data(), CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE, CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  TORCH_CHECK(res == CUDA_SUCCESS, "Could not create a tensor map");
  return tensor_map;
}

}  // namespace tma

using namespace conversion;

struct SelectiveStateUpdateParams {
  uint32_t batch{}, nheads{}, dim{}, dstate{}, ngroups{}, state_cache_size{};
  int32_t pad_slot_id{-1};
  bool dt_softplus{false};

  int64_t x_stride_batch{}, dt_stride_batch{}, B_stride_batch{}, C_stride_batch{},
      out_stride_batch{}, z_stride_batch{};

  void* __restrict__ state{nullptr};  // state_t: (state_cache_size, nheads, dim, dstate)
  void* __restrict__ x{nullptr};      // input_t: (batch, nheads, dim)
  void* __restrict__ dt{
      nullptr};  // weight_t: (batch, nheads) but pretends to be (batch, nheads, dim)
  void* __restrict__ dt_bias{nullptr};  // weight_t (nheads) but pretends to be (nheads, dim)
  void* __restrict__ A{nullptr};  // matrixA_t: (nheads) but pretends to be (nheads, dim, dstate)
  void* __restrict__ B{nullptr};  // input_t: (batch, ngroups, dstate)
  void* __restrict__ C{nullptr};  // input_t: (batch, ngroups, dstate)
  void* __restrict__ D{nullptr};  // weight_t: (nheads) but pretends to be (nheads, dim)
  void* __restrict__ z{nullptr};  // input_t: (batch, nheads, dim)
  void* __restrict__ output{nullptr};               // input_t: (batch, nheads, dim)
  void* __restrict__ state_batch_indices{nullptr};  // state_batch_indices: (batch,)
};

__forceinline__ __device__ float softplus(float x) { return __logf(1.f + __expf(x)); }

__device__ __forceinline__ float thresholded_softplus(float dt_value) {
  constexpr float threshold = 20.f;
  return (dt_value <= threshold) ? softplus(dt_value) : dt_value;
}

template <typename T>
__device__ inline auto make_zero() -> T;

template <>
__device__ inline auto make_zero<float2>() -> float2 {
  return make_float2(0.f, 0.f);
}

__device__ __forceinline__ float warpReduceSum(float val) {
  constexpr auto warpSize = 32;
  for (int s = warpSize / 2; s > 0; s /= 2) {
    val += __shfl_down_sync(UINT32_MAX, val, s);
  }
  return val;
}

template <typename input_t, typename weight_t, typename matrixA_t, typename state_t,
          int rowsPerStage, int dim, int dstate, uint8_t numStages>
struct SharedStorage {
  alignas(128) state_t state[numStages][rowsPerStage * dstate];
  input_t x[dim];
  float out[dim];  // dt is special cause we're gonna store input in there as well
  input_t z[dim];
  input_t B[dstate];
  input_t C[dstate];

  using barrier_t = cuda::barrier<cuda::thread_scope_block>;
  barrier_t bar_empty[numStages];
  barrier_t bar_full[numStages];
  barrier_t bar_consumers;
};

template <typename input_t, typename weight_t, typename matrixA_t, typename state_t, int DIM,
          int DSTATE, int consumerWarps, int rowsPerStage, int numStages = 1>
__global__ void selective_state_update_kernel_producer_consumer_vertical(
    SelectiveStateUpdateParams params, __grid_constant__ CUtensorMap const tensorState) {
  auto* __restrict__ output = reinterpret_cast<input_t*>(params.output);

  auto const* __restrict__ x = reinterpret_cast<input_t const*>(params.x);
  auto const* __restrict__ dt = reinterpret_cast<weight_t const*>(params.dt);
  auto const* __restrict__ A = reinterpret_cast<matrixA_t const*>(params.A);
  auto const* __restrict__ B = reinterpret_cast<input_t const*>(params.B);
  auto const* __restrict__ C = reinterpret_cast<input_t const*>(params.C);
  auto const* __restrict__ D = reinterpret_cast<weight_t const*>(params.D);
  auto const* __restrict__ dt_bias = reinterpret_cast<weight_t const*>(params.dt_bias);
  auto const* __restrict__ z = reinterpret_cast<input_t const*>(params.z);
  auto const* __restrict__ state_batch_indices =
      reinterpret_cast<int const*>(params.state_batch_indices);

  int const nheads = params.nheads;
  int const ngroups = params.ngroups;
  int const dim = params.dim;

  constexpr auto warpSize = 32;
  constexpr auto numWarps = 1 + consumerWarps;

  auto const batch = blockIdx.x;
  auto const head = blockIdx.y;
  auto const group = head / (nheads / ngroups);
  auto lane = threadIdx.x % warpSize;
  auto warp = threadIdx.y;

  auto const state_batch = (state_batch_indices) ? state_batch_indices[batch] : batch;

  using sram_t =
      SharedStorage<input_t, weight_t, matrixA_t, state_t, rowsPerStage, DIM, DSTATE, numStages>;
#pragma nv_diag_suppress 20054
  __shared__ sram_t sram;
#pragma nv_diag_default 20054

  namespace cde = cuda::device::experimental;
  namespace cg = cooperative_groups;

  for (int stage = warp; stage < numStages; stage += numWarps) {
    if (lane > 0) continue;
    constexpr auto num_arrivals = 1 + consumerWarps * warpSize;
    init(&sram.bar_empty[stage], num_arrivals);
    init(&sram.bar_full[stage], num_arrivals);
    // signal to async proxy that barriers are initilized
    cde::fence_proxy_async_shared_cta();
  }
  if (lane == 0 && warp == 0) {
    init(&sram.bar_consumers, warpSize * consumerWarps);
  }
  __syncthreads();

  if (warp == consumerWarps) {
    auto const state_offset = (state_batch * nheads + head) * dim;

    for (int d = 0, stage = 0; d < dim + rowsPerStage * numStages;
         d += rowsPerStage, stage = (stage + 1) % numStages) {
      if (lane == 0) {
        cg::invoke_one(cg::coalesced_threads(), [&]() {
          sram.bar_empty[stage].wait(sram.bar_empty[stage].arrive());

          if (state_batch != params.pad_slot_id) {
            // Writeback
            if (d >= rowsPerStage * numStages) {
              cde::cp_async_bulk_tensor_2d_shared_to_global(
                  &tensorState,
                  /*x*/ 0,
                  /*y*/ state_offset + d - rowsPerStage * numStages, &sram.state[stage][0]);
              cde::cp_async_bulk_commit_group();
              cde::cp_async_bulk_wait_group_read<0>();
            }

            if (d < dim) {
              cde::cp_async_bulk_tensor_2d_global_to_shared(&sram.state[stage][0], &tensorState,
                                                            /*x*/ 0, /*y*/ state_offset + d,
                                                            sram.bar_full[stage]);

              // Unblock the consumers
              auto constexpr bytesState = rowsPerStage * DSTATE * sizeof(state_t);
              auto constexpr bytesToArrive = bytesState;
              auto const _ =
                  cuda::device::barrier_arrive_tx(sram.bar_full[stage], 1, bytesToArrive);
            }
          } else {
            auto const _ = sram.bar_full[stage].arrive();
          }
        });
      }
    }
  } else {  // consumers

    using load_t = float2;
    static constexpr auto vectorizedLoadSize = sizeof(load_t) / sizeof(weight_t);

#pragma unroll
    // Unblock the producer
    for (uint8_t stage = 0; stage < numStages; ++stage) {
      auto const _ = sram.bar_empty[stage].arrive();
    }

    // Load A
    auto const A_value = toFloat(A[head]);

    // Load D
    auto const d_value = D ? toFloat(D[head]) : 0.f;

    // load dt_value
    auto dt_value = toFloat(dt[batch * params.dt_stride_batch + head]);
    if (dt_bias) dt_value += toFloat(dt_bias[head]);
    if (params.dt_softplus) {
      dt_value = thresholded_softplus(dt_value);
    }
    auto const dA = __expf(A_value * dt_value);

    if (warp == 0) {  // Load x, B
      for (auto d = lane * vectorizedLoadSize; d < dim; d += warpSize * vectorizedLoadSize) {
        auto* dst = reinterpret_cast<load_t*>(&sram.x[d]);
        *dst = *reinterpret_cast<load_t const*>(&x[batch * params.x_stride_batch + head * dim + d]);
      }
      for (auto i = lane * vectorizedLoadSize; i < DSTATE; i += warpSize * vectorizedLoadSize) {
        auto* dst = reinterpret_cast<load_t*>(&sram.B[i]);
        *dst = *reinterpret_cast<load_t const*>(
            &B[batch * params.B_stride_batch + group * DSTATE + i]);
      }
    } else if (warp == 1) {  // Load z, C
      for (auto d = lane * vectorizedLoadSize; d < dim; d += warpSize * vectorizedLoadSize) {
        auto* dst = reinterpret_cast<load_t*>(&sram.z[d]);
        *dst =
            z ? *reinterpret_cast<load_t const*>(&z[batch * params.z_stride_batch + head * dim + d])
              : make_zero<load_t>();
      }
      for (auto i = lane * vectorizedLoadSize; i < DSTATE; i += warpSize * vectorizedLoadSize) {
        auto* dst = reinterpret_cast<load_t*>(&sram.C[i]);
        *dst = *reinterpret_cast<load_t const*>(
            &C[batch * params.C_stride_batch + group * DSTATE + i]);
      }
    }

    sram.bar_consumers.wait(sram.bar_consumers.arrive());

    for (auto dBegin = 0, stage = 0; dBegin < dim;
         dBegin += rowsPerStage, stage = (stage + 1) % numStages) {
      // wait for the producer
      sram.bar_full[stage].wait(sram.bar_full[stage].arrive());

#pragma unroll
      for (auto dd = warp; dd < rowsPerStage; dd += consumerWarps) {
        auto d = dBegin + dd;
        float const x_value = toFloat(sram.x[d]);
        float out_value = d_value * x_value * int(lane == 0);  // first lane has the value

        for (int i = lane; i < DSTATE; i += warpSize) {
          auto const state_value = (state_batch != params.pad_slot_id)
                                       ? toFloat(sram.state[stage][dd * DSTATE + i])
                                       : 0.f;
          auto const B_value = toFloat(sram.B[i]);
          auto const C_value = toFloat(sram.C[i]);

          auto const dB = B_value * dt_value;
          auto const new_state = state_value * dA + dB * x_value;

          convertAndStore(&sram.state[stage][dd * DSTATE + i], new_state);
          out_value += new_state * C_value;
        }

        out_value = warpReduceSum(out_value);
        if (lane == 0) {
          sram.out[d] = out_value;
        }
      }

      // Unblock producer
      cde::fence_proxy_async_shared_cta();
      auto _ = sram.bar_empty[stage].arrive();
    }

    // Write output
    sram.bar_consumers.wait(sram.bar_consumers.arrive());
    auto d = warp * warpSize + lane;
    if (d < dim) {
      auto out_value = sram.out[d];
      if (z) {
        float z_value = toFloat(sram.z[d]);
        float sig_z = __fdividef(1.f, (1.f + __expf(0.f - z_value)));
        float silu_z = z_value * sig_z;
        out_value *= silu_z;
      }
      convertAndStore(&output[batch * params.out_stride_batch + head * dim + d], out_value);
    }
  }
}

template <typename input_t, typename weight_t, typename matrixA_t, typename state_t>
void invokeSelectiveStateUpdate(SelectiveStateUpdateParams& params, cudaStream_t stream) {
  auto dispatch_dim_dstate = [&]<int DIM, int DSTATE>() {
    constexpr auto numConsumers = 4;
    constexpr auto numWarps = 1 + numConsumers;
    constexpr auto numStages = 3;
    constexpr auto rowsPerStage = 4 * numConsumers;
    TORCH_CHECK(params.dim % rowsPerStage == 0, "dim must be divisible by rowsPerStage");
    auto scan_func = selective_state_update_kernel_producer_consumer_vertical<
        input_t, weight_t, matrixA_t, state_t, DIM, DSTATE, numConsumers, rowsPerStage, numStages>;

    dim3 block(32, numWarps);
    dim3 grid(params.batch, params.nheads);

    auto nh = params.nheads;
    auto dim = params.dim;

    TORCH_CHECK(reinterpret_cast<uintptr_t>(params.state) % 128 == 0,
                "TMA requires 128B aligned state");
    auto tensorState = tma::createTensorMap<state_t>(
        params.state, params.state_cache_size * nh * dim, DSTATE, rowsPerStage, DSTATE);

    scan_func<<<grid, block, 0, stream>>>(params, tensorState);
  };

  auto dispatch_dstate = [&]<int DIM>() {
    switch (params.dstate) {
      case 64:
        dispatch_dim_dstate.template operator()<DIM, 64>();
        break;
      case 128:
        dispatch_dim_dstate.template operator()<DIM, 128>();
        break;
      case 256:
        dispatch_dim_dstate.template operator()<DIM, 256>();
        break;
      default:
        TORCH_CHECK(false, "Unsupported dstate value. Supported values are: 64, 128, 256");
    }
  };

  switch (params.dim) {
    case 64:
      dispatch_dstate.template operator()<64>();
      break;
    case 128:
      dispatch_dstate.template operator()<128>();
      break;
    default:
      TORCH_CHECK(false, "Unsupported dim value. Supported values are: 64, 128");
  }
}

}  // namespace flashinfer::mamba

using namespace flashinfer::mamba;

void selective_state_update(at::Tensor state, at::Tensor x, at::Tensor dt, at::Tensor output,
                            at::Tensor A, at::Tensor B, at::Tensor C, at::Tensor D,
                            std::optional<at::Tensor> z, std::optional<at::Tensor> dt_bias,
                            bool dt_softplus, std::optional<at::Tensor> state_batch_indices,
                            int64_t pad_slot_id) {
  auto const batch = x.size(0);
  auto const state_cache_size = state.size(0);
  auto const nheads = state.size(1);
  auto const dim = state.size(2);
  auto const dstate = state.size(3);
  auto const ngroups = B.size(1);

  TORCH_CHECK(state_cache_size >= batch, "state.size(0) must be >= x.size(0)");
  TORCH_CHECK(nheads % ngroups == 0, "nheads must be divisible by ngroups");
  TORCH_CHECK(state.is_contiguous(), "state must be contiguous");
  TORCH_CHECK(dt.stride(1) == 1 && dt.stride(2) == 0, "dt must be (batch, nheads) broadcast");
  TORCH_CHECK(A.stride(1) == 0 && A.stride(2) == 0, "A must be (nheads,) broadcast");
  TORCH_CHECK(D.stride(0) == 1 && D.stride(1) == 0, "D must be (nheads,) broadcast");

  SelectiveStateUpdateParams p;

  p.batch = batch;
  p.nheads = nheads;
  p.dim = dim;
  p.dstate = dstate;
  p.ngroups = ngroups;
  p.state_cache_size = state_cache_size;
  p.dt_softplus = dt_softplus;
  p.pad_slot_id = pad_slot_id;

  p.x_stride_batch = x.stride(0);
  p.dt_stride_batch = dt.stride(0);
  p.B_stride_batch = B.stride(0);
  p.C_stride_batch = C.stride(0);
  p.out_stride_batch = output.stride(0);
  if (state_batch_indices.has_value())
    p.state_batch_indices = state_batch_indices.value().data_ptr();

  p.state = state.data_ptr();
  p.x = x.data_ptr();
  p.dt = dt.data_ptr();
  p.output = output.data_ptr();
  if (dt_bias.has_value()) {
    TORCH_CHECK(dt_bias.value().stride(0) == 1 && dt_bias.value().stride(1) == 0,
                "dt_bias must be (nheads,) broadcast");
    p.dt_bias = dt_bias.value().data_ptr();
  }
  if (z.has_value()) {
    p.z = z.value().data_ptr();
    p.z_stride_batch = z.value().stride(0);
  }
  p.A = A.data_ptr();
  p.B = B.data_ptr();
  p.C = C.data_ptr();
  p.D = D.data_ptr();

  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  TORCH_CHECK(state.scalar_type() == at::kBFloat16 && x.scalar_type() == at::kBFloat16 &&
                  dt.scalar_type() == at::kBFloat16 && A.scalar_type() == at::kFloat,
              "Only state/input/weight=bfloat16, matrixA=float32 is supported");

  invokeSelectiveStateUpdate<nv_bfloat16, nv_bfloat16, float, nv_bfloat16>(p, stream);
}
"""

CPP_SRC = r"""
void selective_state_update(at::Tensor state, at::Tensor x, at::Tensor dt, at::Tensor output,
                            at::Tensor A, at::Tensor B, at::Tensor C, at::Tensor D,
                            std::optional<at::Tensor> z, std::optional<at::Tensor> dt_bias,
                            bool dt_softplus, std::optional<at::Tensor> state_batch_indices,
                            int64_t pad_slot_id);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="mamba_selective_state_update_sm90",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["selective_state_update"],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "-std=c++20",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-gencode=arch=compute_90a,code=sm_90a",
            ],
            extra_cflags=["-O3", "-std=c++20"],
            extra_ldflags=["-lcuda"],
            build_directory=_build_dir(),
        )
    return _MODULE


def _build_dir():
    d = os.path.join(
        os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_ext_mamba_ssu_sm90"),
        "mamba_selective_state_update_sm90",
    )
    os.makedirs(d, exist_ok=True)
    return d


def optimized_impl(
    *,
    state_reference,
    state_optimized,
    x,
    dt,
    A,
    B,
    C,
    D,
    z,
    dt_bias,
    dt_softplus,
    state_batch_indices,
    pad_slot_id,
):
    module = _get_module()

    # The state cache is advanced in place; this implementation owns state_optimized.
    state = state_optimized

    if state.dim() == 3:
        state = state.unsqueeze(1)
    if x.dim() == 2:
        x = x.unsqueeze(1)
    if dt.dim() == 2:
        dt = dt.unsqueeze(1)
    if A.dim() == 2:
        A = A.unsqueeze(0)
    if B.dim() == 2:
        B = B.unsqueeze(1)
    if C.dim() == 2:
        C = C.unsqueeze(1)
    if D.dim() == 1:
        D = D.unsqueeze(0)
    if z is not None and z.dim() == 2:
        z = z.unsqueeze(1)
    if dt_bias is not None and dt_bias.dim() == 1:
        dt_bias = dt_bias.unsqueeze(0)

    output = torch.empty_like(x)
    module.selective_state_update(
        state,
        x,
        dt,
        output,
        A,
        B,
        C,
        D,
        z,
        dt_bias,
        dt_softplus,
        state_batch_indices,
        pad_slot_id,
    )
    return output, state
