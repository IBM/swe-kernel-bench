# Upstream legal notices.
# Copyright (c) 2024 by FlashInfer team.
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

"""GDN gated-delta-rule decode, T=1, BF16 hidden state -- ILP variant.

H is never staged in shared memory: each thread group (one warp) streams
``ILP_ROWS = 8`` V-rows of H straight from global memory into registers with
vectorized BF16 loads, keeps them in FP32 for the decay / dot-product / rank-1
update, and writes them straight back.  The eight independent row chains give
enough instruction-level parallelism to hide the global-memory latency, the
cross-lane reductions are warp-shuffle butterflies (no shared memory, no
__syncthreads), and each CTA owns ``tile_v`` V-rows where tile_v is chosen from
{32, 64, 128} so the grid provides at least ~4 waves of blocks.

The paired FP32 accumulators are updated through a packed F32x2 FMA on SM100+,
which retires both lanes of each pair in a single issue slot; on SM90 and below
that instruction does not exist and the pair falls back to two scalar FMAs.
"""

import math
import os

import torch
from torch.utils.cpp_extension import load_inline

ILP_ROWS = 8
NUM_THREADS_ILP = 128
VEC_SIZE_ILP = 4
ILP_BATCH_THRESHOLD = 16

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#define ILP_ROWS 8
#define VEC_SIZE 4

// ==============================================================================
// PAIRED FMA HELPERS
// ==============================================================================
// On SM100+ (Blackwell) the packed F32x2 FMA instruction does two FP32 FMAs in
// one issue slot; it does not exist on SM90 and below, where the pair is done
// with two scalar FMAs instead.  USE_PACKED_FMA is a template parameter chosen
// from the device compute capability at launch time.

__device__ __forceinline__ void fma_pair_packed(float& d1, float& d2, float a1,
                                                float a2, float b1, float b2,
                                                float c1, float c2) {
#if __CUDA_ARCH__ >= 1000
  float2 fa = make_float2(a1, a2);
  float2 fb = make_float2(b1, b2);
  float2 fc = make_float2(c1, c2);
  float2 fd;
  asm volatile("fma.rn.f32x2 %0, %1, %2, %3;\n"
               : "=l"(*reinterpret_cast<uint64_t*>(&fd))
               : "l"(*reinterpret_cast<const uint64_t*>(&fa)),
                 "l"(*reinterpret_cast<const uint64_t*>(&fb)),
                 "l"(*reinterpret_cast<const uint64_t*>(&fc)));
  d1 = fd.x;
  d2 = fd.y;
#else
  d1 = fmaf(a1, b1, c1);
  d2 = fmaf(a2, b2, c2);
#endif
}

// (a1*b1+c1, a2*b2+c2) -- packed on SM100+, two scalar FMAs otherwise.
template <bool USE_PACKED_FMA>
__device__ __forceinline__ void fma_pair(float& d1, float& d2, float a1, float a2,
                                         float b1, float b2, float c1, float c2) {
  if (USE_PACKED_FMA) {
    fma_pair_packed(d1, d2, a1, a2, b1, b2, c1, c2);
  } else {
    d1 = fmaf(a1, b1, c1);
    d2 = fmaf(a2, b2, c2);
  }
}

// (a1*b1, a2*b2) -- the PR expresses this as a packed FMA against zero.
template <bool USE_PACKED_FMA>
__device__ __forceinline__ void fma_pair_mul(float& d1, float& d2, float a1,
                                             float a2, float b1, float b2) {
  if (USE_PACKED_FMA) {
    fma_pair_packed(d1, d2, a1, a2, b1, b2, 0.0f, 0.0f);
  } else {
    d1 = a1 * b1;
    d2 = a2 * b2;
  }
}

// TILE_V is a template parameter: 32, 64 or 128 V-rows per CTA.
// USE_PACKED_FMA selects the SM100+ packed-F32x2 FMA path.
template <int TILE_V, bool USE_PACKED_FMA>
__global__ __launch_bounds__(128) void gdn_decode_bf16state_ilp_kernel(
    __nv_bfloat16* __restrict__ h0_source,  // [B*HV, V, K] BF16
    const float* __restrict__ A_log,        // [HV]
    const __nv_bfloat16* __restrict__ a,    // [B, 1, HV]
    const float* __restrict__ dt_bias,      // [HV]
    const __nv_bfloat16* __restrict__ q,    // [B, 1, H, K]
    const __nv_bfloat16* __restrict__ k,    // [B, 1, H, K]
    const __nv_bfloat16* __restrict__ v,    // [B, 1, HV, V]
    const __nv_bfloat16* __restrict__ b,    // [B, 1, HV]
    __nv_bfloat16* __restrict__ o,          // [B, 1, HV, V]
    float softplus_beta, float softplus_threshold, float scale, int HV, int H, int K,
    int V, int num_v_tiles) {
  const int tidx = threadIdx.x;
  const int lane_id = tidx & 31;
  const int warp_idx = tidx >> 5;

  // 4 groups (= 4 warps), each a full warp of 32 threads
  const int num_groups = 4;
  const int group_idx = warp_idx;
  const int lane_in_group = lane_id;

  const int batch_idx = blockIdx.x;

  // Decode block index: (i_n, i_hv, i_v)
  const int i_v = batch_idx % num_v_tiles;
  const int tmp = batch_idx / num_v_tiles;
  const int i_hv = tmp % HV;
  const int i_n = tmp / HV;
  const int i_h = i_hv / (HV / H);

  const float r_A_log = A_log[i_hv];
  const float r_dt_bias = dt_bias[i_hv];

  float r_q[VEC_SIZE];
  float r_k[VEC_SIZE];
  float r_h[ILP_ROWS][VEC_SIZE];

  // Gate values: only lane 0 computes, then broadcast
  const float r_a_val = __bfloat162float(a[i_n * HV + i_hv]);
  const float r_b_val = __bfloat162float(b[i_n * HV + i_hv]);

  float r_g = 0.0f;
  float r_beta = 0.0f;
  if (lane_id == 0) {
    float x = r_a_val + r_dt_bias;
    float beta_x = softplus_beta * x;
    float softplus_x = 0.0f;
    if (beta_x <= softplus_threshold) {
      float exp_beta_x = __expf(beta_x);
      softplus_x = (1.0f / softplus_beta) * __logf(1.0f + exp_beta_x);
    } else {
      softplus_x = x;
    }
    float r_g_value = -__expf(r_A_log) * softplus_x;
    r_beta = 1.0f / (1.0f + __expf(-r_b_val));
    r_g = __expf(r_g_value);
  }
  r_g = __shfl_sync(0xFFFFFFFFu, r_g, 0, 32);
  r_beta = __shfl_sync(0xFFFFFFFFu, r_beta, 0, 32);

  // Load q, k as BF16 with a single vectorized (64-bit = 4 x BF16) load each
  {
    const __nv_bfloat16* q_ptr = q + (size_t)(i_n * H + i_h) * K + lane_in_group * VEC_SIZE;
    const __nv_bfloat16* k_ptr = k + (size_t)(i_n * H + i_h) * K + lane_in_group * VEC_SIZE;
    ushort4 qv = *reinterpret_cast<const ushort4*>(q_ptr);
    ushort4 kv = *reinterpret_cast<const ushort4*>(k_ptr);
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qv);
    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      r_q[i] = __bfloat162float(qb[i]);
      r_k[i] = __bfloat162float(kb[i]);
    }
  }

  // L2 normalization of Q and K (warp reduction over the full K = 128)
  {
    float sum_q = 0.0f, sum_k = 0.0f;
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      sum_q += r_q[i] * r_q[i];
      sum_k += r_k[i] * r_k[i];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off, 32);
      sum_k += __shfl_xor_sync(0xFFFFFFFFu, sum_k, off, 32);
    }
    float inv_norm_q = rsqrtf(sum_q + 1e-6f);
    float inv_norm_k = rsqrtf(sum_k + 1e-6f);
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      r_q[i] *= inv_norm_q;
      r_k[i] *= inv_norm_k;
    }
  }

#pragma unroll
  for (int i = 0; i < VEC_SIZE; ++i) r_q[i] *= scale;

  // ==================================================================
  // Main loop: process V rows with 8-row ILP
  // ==================================================================
  const int flat_state_idx = i_n * HV + i_hv;
  const int rows_per_group = TILE_V / num_groups;
  const int eighth_rows = rows_per_group / ILP_ROWS;

  __nv_bfloat16* h_base = h0_source + (size_t)flat_state_idx * V * K;

#pragma unroll
  for (int row_oct = 0; row_oct < eighth_rows; ++row_oct) {
    const int v_base = i_v * TILE_V + group_idx * rows_per_group + row_oct * ILP_ROWS;

    // Pointers for the 8 V-rows handled by this iteration
    __nv_bfloat16* hp[ILP_ROWS];
#pragma unroll
    for (int r = 0; r < ILP_ROWS; ++r) {
      hp[r] = h_base + (size_t)(v_base + r) * K + lane_in_group * VEC_SIZE;
    }

    // Vectorized BF16 loads (64-bit = 4 BF16 elements per load), 8 in flight
    ushort4 hraw[ILP_ROWS];
#pragma unroll
    for (int r = 0; r < ILP_ROWS; ++r) {
      hraw[r] = *reinterpret_cast<const ushort4*>(hp[r]);
    }

    // Convert BF16 -> FP32, apply decay, AND compute dot products h@k in one pass
    float s[ILP_ROWS], sb[ILP_ROWS];
#pragma unroll
    for (int r = 0; r < ILP_ROWS; ++r) {
      s[r] = 0.0f;
      sb[r] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < VEC_SIZE; i += 2) {
      // Convert + decay for pairs of elements
#pragma unroll
      for (int r = 0; r < ILP_ROWS; ++r) {
        const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&hraw[r]);
        fma_pair_mul<USE_PACKED_FMA>(r_h[r][i], r_h[r][i + 1],
                                     __bfloat162float(hb[i]),
                                     __bfloat162float(hb[i + 1]), r_g, r_g);
      }
#pragma unroll
      for (int r = 0; r < ILP_ROWS; ++r) {
        fma_pair<USE_PACKED_FMA>(s[r], sb[r], r_h[r][i], r_h[r][i + 1], r_k[i],
                                 r_k[i + 1], s[r], sb[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < ILP_ROWS; ++r) s[r] += sb[r];

    // Interleaved butterfly reduction over all 8 s-values
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
      for (int r = 0; r < ILP_ROWS; ++r) {
        s[r] += __shfl_xor_sync(0xFFFFFFFFu, s[r], off, 32);
      }
    }

    // Delta rule update - vectorized V load (8 consecutive BF16 elements)
    const __nv_bfloat16* v_ptr = v + (size_t)(i_n * HV + i_hv) * V + v_base;
    uint4 vraw = *reinterpret_cast<const uint4*>(v_ptr);
    const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vraw);
    float vn[ILP_ROWS];
#pragma unroll
    for (int r = 0; r < ILP_ROWS; ++r) {
      vn[r] = (__bfloat162float(vb[r]) - s[r]) * r_beta;
    }

    // Rank-1 update + output dot products h@q
    float ov[ILP_ROWS], ovb[ILP_ROWS];
#pragma unroll
    for (int r = 0; r < ILP_ROWS; ++r) {
      ov[r] = 0.0f;
      ovb[r] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < VEC_SIZE; i += 2) {
      // Rank-1 update: h += k * vn (paired FMA)
#pragma unroll
      for (int r = 0; r < ILP_ROWS; ++r) {
        fma_pair<USE_PACKED_FMA>(r_h[r][i], r_h[r][i + 1], r_k[i], r_k[i + 1],
                                 vn[r], vn[r], r_h[r][i], r_h[r][i + 1]);
      }
      // Output dot product: o += h * q (paired FMA)
#pragma unroll
      for (int r = 0; r < ILP_ROWS; ++r) {
        fma_pair<USE_PACKED_FMA>(ov[r], ovb[r], r_h[r][i], r_h[r][i + 1], r_q[i],
                                 r_q[i + 1], ov[r], ovb[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < ILP_ROWS; ++r) ov[r] += ovb[r];

    // Interleaved butterfly reduction over all 8 o-values
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
      for (int r = 0; r < ILP_ROWS; ++r) {
        ov[r] += __shfl_xor_sync(0xFFFFFFFFu, ov[r], off, 32);
      }
    }

    // Write output: pack into BF16 and do one vectorized 128-bit store
    if (lane_in_group == 0) {
      __nv_bfloat16 obf[ILP_ROWS];
#pragma unroll
      for (int r = 0; r < ILP_ROWS; ++r) obf[r] = __float2bfloat16(ov[r]);
      __nv_bfloat16* o_ptr = o + (size_t)(i_n * HV + i_hv) * V + v_base;
      *reinterpret_cast<uint4*>(o_ptr) = *reinterpret_cast<const uint4*>(obf);
    }

    // Write updated H back to GMEM: FP32 regs -> BF16 -> vectorized store
#pragma unroll
    for (int r = 0; r < ILP_ROWS; ++r) {
      __nv_bfloat16 hb[VEC_SIZE];
#pragma unroll
      for (int i = 0; i < VEC_SIZE; ++i) hb[i] = __float2bfloat16(r_h[r][i]);
      *reinterpret_cast<ushort4*>(hp[r]) = *reinterpret_cast<const ushort4*>(hb);
    }
  }
}

void gdn_decode_ilp(at::Tensor h_state, at::Tensor A_log, at::Tensor a,
                    at::Tensor dt_bias, at::Tensor q, at::Tensor k, at::Tensor v,
                    at::Tensor b, at::Tensor o, double softplus_beta,
                    double softplus_threshold, double scale, int64_t tile_v,
                    bool use_packed_fma) {
  int B = q.size(0);
  int H = q.size(2);
  int K = q.size(3);
  int HV = v.size(2);
  int V = v.size(3);

  int num_v_tiles = (V + tile_v - 1) / tile_v;
  int grid_size = B * HV * num_v_tiles;

  auto stream = c10::cuda::getCurrentCUDAStream();

  auto* h_ptr = reinterpret_cast<__nv_bfloat16*>(h_state.data_ptr());
  auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  auto* k_ptr = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
  auto* v_ptr = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
  auto* a_ptr = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr());
  auto* b_ptr = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr());
  auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(o.data_ptr());
  const float* A_ptr = A_log.data_ptr<float>();
  const float* dt_ptr = dt_bias.data_ptr<float>();

#define LAUNCH(TV, PACKED)                                                            \
  gdn_decode_bf16state_ilp_kernel<TV, PACKED><<<grid_size, 128, 128, stream>>>(        \
      h_ptr, A_ptr, a_ptr, dt_ptr, q_ptr, k_ptr, v_ptr, b_ptr, o_ptr,                  \
      (float)softplus_beta, (float)softplus_threshold, (float)scale, HV, H, K, V,       \
      num_v_tiles)

  if (use_packed_fma) {
    if (tile_v == 128) {
      LAUNCH(128, true);
    } else if (tile_v == 64) {
      LAUNCH(64, true);
    } else {
      LAUNCH(32, true);
    }
  } else {
    if (tile_v == 128) {
      LAUNCH(128, false);
    } else if (tile_v == 64) {
      LAUNCH(64, false);
    } else {
      LAUNCH(32, false);
    }
  }
#undef LAUNCH
}
"""

_CPP_SRC = r"""
void gdn_decode_ilp(at::Tensor h_state, at::Tensor A_log, at::Tensor a,
                    at::Tensor dt_bias, at::Tensor q, at::Tensor k, at::Tensor v,
                    at::Tensor b, at::Tensor o, double softplus_beta,
                    double softplus_threshold, double scale, int64_t tile_v,
                    bool use_packed_fma);
"""

_MOD = None


def _use_packed_fma() -> bool:
    """The packed F32x2 FMA instruction exists only on SM100+ (Blackwell)."""
    major, _ = torch.cuda.get_device_capability()
    return major >= 10


def _get_module():
    global _MOD
    if _MOD is None:
        major, minor = torch.cuda.get_device_capability()
        # Build for exactly the running device so the packed-F32x2 FMA path is
        # emitted on SM100+ (the instruction does not assemble for older arches).
        # Hopper/Blackwell need the arch-accelerated ("a") variant.
        arch = f"{major}.{minor}" + ("a" if major >= 9 else "")
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch
        _MOD = load_inline(
            name="gdn_decode_bf16_state_ilp_sm" + arch.replace(".", ""),
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["gdn_decode_ilp"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _MOD


_NUM_SMS = None


def _num_sms():
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count
    return _NUM_SMS


def _select_tile_v_for_batch(B: int, HV: int, V: int) -> int:
    """Select tile_v for the ILP kernel based on batch size.

    Each block handles tile_v V-rows, grid = B * HV * (V / tile_v).  Aim for at
    least ~4 waves of blocks; tile_v must be a multiple of 32 (4 groups *
    ILP_ROWS=8) and divide V=128, so valid values are 32, 64, 128.
    """
    for tv in (128, 64, 32):
        num_v_tiles = V // tv
        grid_size = B * HV * num_v_tiles
        if grid_size >= 4 * _num_sms():
            return tv
    return 32


def optimized_impl(
    *,
    A_log,
    a,
    dt_bias,
    q,
    k,
    v,
    b,
    initial_state_source,
    softplus_beta=1.0,
    softplus_threshold=20.0,
    scale=None,
):
    """Gated delta rule decode for T=1 with BF16 H state.

    Returns (output [B, 1, HV, V], updated H state [B, HV, V, K]).
    The H state is updated by the kernel on a private copy of
    ``initial_state_source``, which is returned as the second element.
    """
    B, T, H, K = q.shape
    assert T == 1, f"This kernel only supports T=1, got T={T}"
    HV = v.shape[2]
    V = v.shape[3]
    assert K == 128 and V == 128
    assert initial_state_source.dtype == torch.bfloat16

    if scale is None:
        scale = 1.0 / math.sqrt(K)

    output = torch.empty(B, T, HV, V, device=q.device, dtype=q.dtype)
    # The kernel updates H in place; work on a private copy so the caller's
    # state tensor can be reused across calls.
    h_state = initial_state_source.clone()

    tile_v = _select_tile_v_for_batch(B, HV, V)

    mod = _get_module()
    mod.gdn_decode_ilp(
        h_state,
        A_log.contiguous(),
        a.contiguous(),
        dt_bias.contiguous(),
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        b.contiguous(),
        output,
        float(softplus_beta),
        float(softplus_threshold),
        float(scale),
        int(tile_v),
        _use_packed_fma(),
    )
    return output, h_state
