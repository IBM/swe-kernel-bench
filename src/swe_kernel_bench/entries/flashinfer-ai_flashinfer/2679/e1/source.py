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

"""GDN gated-delta-rule decode, T=1, BF16 hidden state.

One CTA per (batch, value-head).  H [V=128, K=128] is processed as four
32(V) x 128(K) chunks: each chunk is brought from global into shared memory with
async copies (double buffered two chunks ahead), K is held persistently in
registers, and the per-chunk dot products are reduced across the four warps
through shared memory.  Updated H is written back to shared memory as BF16 and
stored to global with 128-bit stores.
"""

import math

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#define H_SMEM_STRIDE 136  // 128 + 8 padding elements

__device__ __forceinline__ void cp_async_128(void* smem_ptr, const void* gmem_ptr) {
  unsigned smem_int = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_int),
               "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// Load a 32(V) x 128(K) BF16 chunk of H from GMEM into padded SMEM using
// 128-bit async copies.  128 threads, 8 elements each -> 4 iterations.
__device__ __forceinline__ void load_h_chunk_async(__nv_bfloat16* h_sh,
                                                   const __nv_bfloat16* h_global,
                                                   int tidx, int row_offset) {
  // thread layout (16, 8) x 8 elements, iterated over (2, 2) subtiles of (16, 64)
  int t_row = tidx / 8;
  int t_col = (tidx % 8) * 8;
#pragma unroll
  for (int row_iter = 0; row_iter < 2; ++row_iter) {
#pragma unroll
    for (int col_iter = 0; col_iter < 2; ++col_iter) {
      int r = row_iter * 16 + t_row;
      int c = col_iter * 64 + t_col;
      cp_async_128(&h_sh[r * H_SMEM_STRIDE + c],
                   &h_global[(row_offset + r) * 128 + c]);
    }
  }
}

// Store a 32 x 128 BF16 chunk from padded SMEM back to GMEM with 128-bit stores.
__device__ __forceinline__ void store_h_smem_to_gmem(const __nv_bfloat16* h_sh,
                                                     __nv_bfloat16* h_out, int tidx,
                                                     int v_row_offset) {
  int t_row = tidx / 8;
  int t_col = (tidx % 8) * 8;
#pragma unroll
  for (int row_iter = 0; row_iter < 2; ++row_iter) {
#pragma unroll
    for (int col_iter = 0; col_iter < 2; ++col_iter) {
      int r = row_iter * 16 + t_row;
      int c = col_iter * 64 + t_col;
      uint4 val = *reinterpret_cast<const uint4*>(&h_sh[r * H_SMEM_STRIDE + c]);
      *reinterpret_cast<uint4*>(&h_out[(v_row_offset + r) * 128 + c]) = val;
    }
  }
}

__device__ __forceinline__ void compute_single_gate(float alpha, float beta_raw,
                                                    float dt_bias_val, float A_log_val,
                                                    float softplus_beta,
                                                    float softplus_threshold,
                                                    float* g_exp_out, float* beta_out) {
  float x = alpha + dt_bias_val;
  float beta_x = softplus_beta * x;
  float softplus_x;
  if (beta_x <= softplus_threshold) {
    softplus_x = (1.0f / softplus_beta) * __logf(1.0f + __expf(beta_x));
  } else {
    softplus_x = x;
  }
  float g = -__expf(A_log_val) * softplus_x;
  *g_exp_out = __expf(g);
  *beta_out = 1.0f / (1.0f + __expf(-beta_raw));
}

__global__ __launch_bounds__(128) void gated_delta_rule_decode_kernel_seqlen1(
    const __nv_bfloat16* __restrict__ gQ,  // [B, 1, H, K]
    const __nv_bfloat16* __restrict__ gK,  // [B, 1, H, K]
    const __nv_bfloat16* __restrict__ gV,  // [B, 1, HV, V]
    const __nv_bfloat16* __restrict__ ga,  // [B, 1, HV]
    const __nv_bfloat16* __restrict__ gb,  // [B, 1, HV]
    const float* __restrict__ gA_log,      // [HV]
    const float* __restrict__ gdt_bias,    // [HV]
    __nv_bfloat16* __restrict__ gH,        // [B, HV, V, K]
    __nv_bfloat16* __restrict__ gO,        // [B, 1, HV, V]
    float scale, float softplus_beta, float softplus_threshold, float eps, int H,
    int HV) {
  const int tidx = threadIdx.x;
  const int bidx = blockIdx.x;

  const int batch_idx = bidx / HV;
  const int value_head_idx = bidx % HV;
  const int query_head_idx = value_head_idx / (HV / H);

  const int warp_idx = tidx / 32;
  const int lane_idx = tidx % 32;

  extern __shared__ char smem_raw[];
  __nv_bfloat16* h_sh = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  const int chunk_elems = 32 * H_SMEM_STRIDE;
  __nv_bfloat16* h_sh_chunk[4] = {h_sh, h_sh + chunk_elems, h_sh + 2 * chunk_elems,
                                  h_sh + 3 * chunk_elems};
  float* fsmem = reinterpret_cast<float*>(h_sh + 4 * chunk_elems);
  float* q_sh = fsmem;                // 128
  float* k_sh = fsmem + 128;          // 128
  float* pred_sh = fsmem + 256;       // [32, 4] stride (1, 32)
  float* out_sh = fsmem + 256 + 128;  // [32, 4] stride (1, 32)
  float* v_sh = fsmem + 256 + 256;    // 128

  // Gates
  float alpha = __bfloat162float(ga[(batch_idx * HV) + value_head_idx]);
  float beta_raw = __bfloat162float(gb[(batch_idx * HV) + value_head_idx]);
  float g_exp, beta;
  compute_single_gate(alpha, beta_raw, gdt_bias[value_head_idx],
                      gA_log[value_head_idx], softplus_beta, softplus_threshold, &g_exp,
                      &beta);

  const __nv_bfloat16* h_global = gH + (size_t)(batch_idx * HV + value_head_idx) * 128 * 128;
  __nv_bfloat16* h_out = gH + (size_t)(batch_idx * HV + value_head_idx) * 128 * 128;

  // Launch first 2 async H chunk loads
  load_h_chunk_async(h_sh_chunk[0], h_global, tidx, 0);
  cp_async_commit();
  load_h_chunk_async(h_sh_chunk[1], h_global, tidx, 32);
  cp_async_commit();

  // L2 normalization of Q/K by warp 0
  const __nv_bfloat16* q_head = gQ + (size_t)(batch_idx * H + query_head_idx) * 128;
  const __nv_bfloat16* k_head = gK + (size_t)(batch_idx * H + query_head_idx) * 128;
  if (warp_idx == 0) {
    float q_reg[4], k_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      q_reg[i] = __bfloat162float(q_head[lane_idx + i * 32]);
      k_reg[i] = __bfloat162float(k_head[lane_idx + i * 32]);
    }
    float q_sum = 0.f, q_sum2 = 0.f, k_sum = 0.f, k_sum2 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      q_sum = fmaf(q_reg[i], q_reg[i], q_sum);
      q_sum2 = fmaf(q_reg[i + 1], q_reg[i + 1], q_sum2);
      k_sum = fmaf(k_reg[i], k_reg[i], k_sum);
      k_sum2 = fmaf(k_reg[i + 1], k_reg[i + 1], k_sum2);
    }
    q_sum += q_sum2;
    k_sum += k_sum2;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      q_sum += __shfl_xor_sync(0xFFFFFFFFu, q_sum, 1 << i, 32);
      k_sum += __shfl_xor_sync(0xFFFFFFFFu, k_sum, 1 << i, 32);
    }
    float q_norm = rsqrtf(q_sum + eps);
    float k_norm = rsqrtf(k_sum + eps);
    float q_scale_factor = q_norm * scale;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      q_sh[lane_idx + i * 32] = q_reg[i] * q_scale_factor;
      k_sh[lane_idx + i * 32] = k_reg[i] * k_norm;
    }
  }
  __syncthreads();

  // Load V into SMEM as FP32
  const __nv_bfloat16* v_head = gV + (size_t)(batch_idx * HV + value_head_idx) * 128;
  v_sh[tidx] = __bfloat162float(v_head[tidx]);

  float h_chunk[32];
  float k_chunk[32];  // PERSISTENT K
  float qk_temp[32];

  const int k_base = warp_idx * 32;
#pragma unroll
  for (int i = 0; i < 32; ++i) k_chunk[i] = k_sh[k_base + i];

  __nv_bfloat16* o_head = gO + (size_t)(batch_idx * HV + value_head_idx) * 128;

#pragma unroll 1
  for (int chunk = 0; chunk < 4; ++chunk) {
    if (chunk == 0) {
      cp_async_wait<1>();
      __syncthreads();
    } else if (chunk == 1) {
      cp_async_wait<0>();
      __syncthreads();
      load_h_chunk_async(h_sh_chunk[2], h_global, tidx, 64);
      cp_async_commit();
      load_h_chunk_async(h_sh_chunk[3], h_global, tidx, 96);
      cp_async_commit();
      store_h_smem_to_gmem(h_sh_chunk[0], h_out, tidx, 0);
    } else if (chunk == 2) {
      cp_async_wait<1>();
      __syncthreads();
      store_h_smem_to_gmem(h_sh_chunk[1], h_out, tidx, 32);
    } else {
      cp_async_wait<0>();
      __syncthreads();
      store_h_smem_to_gmem(h_sh_chunk[2], h_out, tidx, 64);
    }

    const __nv_bfloat16* h_cur = h_sh_chunk[chunk];

    float pred = 0.f, pred2 = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
      h_chunk[i] = __bfloat162float(h_cur[lane_idx * H_SMEM_STRIDE + k_base + i]) * g_exp;
      h_chunk[i + 1] =
          __bfloat162float(h_cur[lane_idx * H_SMEM_STRIDE + k_base + i + 1]) * g_exp;
    }
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
      pred = fmaf(h_chunk[i], k_chunk[i], pred);
      pred2 = fmaf(h_chunk[i + 1], k_chunk[i + 1], pred2);
    }
    pred += pred2;

    pred_sh[lane_idx + warp_idx * 32] = pred;
    __syncthreads();
    float pred_final = pred_sh[lane_idx] + pred_sh[lane_idx + 32] +
                       pred_sh[lane_idx + 64] + pred_sh[lane_idx + 96];

    float v_val = (v_sh[chunk * 32 + lane_idx] - pred_final) * beta;

#pragma unroll
    for (int i = 0; i < 32; i += 2) {
      h_chunk[i] = fmaf(k_chunk[i], v_val, h_chunk[i]);
      h_chunk[i + 1] = fmaf(k_chunk[i + 1], v_val, h_chunk[i + 1]);
    }

#pragma unroll
    for (int i = 0; i < 32; ++i) qk_temp[i] = q_sh[k_base + i];

    float out = 0.f, out2 = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
      out = fmaf(h_chunk[i], qk_temp[i], out);
      out2 = fmaf(h_chunk[i + 1], qk_temp[i + 1], out2);
    }
    out += out2;

    out_sh[lane_idx + warp_idx * 32] = out;
    __syncthreads();
    float out_final = out_sh[lane_idx] + out_sh[lane_idx + 32] + out_sh[lane_idx + 64] +
                      out_sh[lane_idx + 96];

    // Write updated H chunk back to SMEM as BF16
    __nv_bfloat16* h_wr = h_sh_chunk[chunk];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      h_wr[lane_idx * H_SMEM_STRIDE + k_base + i] = __float2bfloat16(h_chunk[i]);
    }
    if (warp_idx == 0) {
      o_head[chunk * 32 + lane_idx] = __float2bfloat16(out_final);
    }
  }

  __syncthreads();
  store_h_smem_to_gmem(h_sh_chunk[3], h_out, tidx, 96);
}

void gdn_decode_seqlen1(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor a,
                        at::Tensor b, at::Tensor A_log, at::Tensor dt_bias,
                        at::Tensor h_state, at::Tensor o, double scale,
                        double softplus_beta, double softplus_threshold, double eps) {
  int B = q.size(0);
  int H = q.size(2);
  int HV = v.size(2);

  const int chunk_elems = 32 * H_SMEM_STRIDE;
  size_t smem_bytes = 4 * chunk_elems * sizeof(__nv_bfloat16) + (128 + 128 + 128 + 128 + 128) * sizeof(float);

  auto stream = c10::cuda::getCurrentCUDAStream();
  gated_delta_rule_decode_kernel_seqlen1<<<B * HV, 128, smem_bytes, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(h_state.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(o.data_ptr()), (float)scale, (float)softplus_beta,
      (float)softplus_threshold, (float)eps, H, HV);
}
"""

_CPP_SRC = r"""
void gdn_decode_seqlen1(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor a,
                        at::Tensor b, at::Tensor A_log, at::Tensor dt_bias,
                        at::Tensor h_state, at::Tensor o, double scale,
                        double softplus_beta, double softplus_threshold, double eps);
"""

_MOD = None


def _get_module():
    global _MOD
    if _MOD is None:
        _MOD = load_inline(
            name="gdn_decode_bf16_state_chunk32x128",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["gdn_decode_seqlen1"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _MOD


def source_impl(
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

    mod = _get_module()
    mod.gdn_decode_seqlen1(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        a.contiguous(),
        b.contiguous(),
        A_log.contiguous(),
        dt_bias.contiguous(),
        h_state,
        output,
        float(scale),
        float(softplus_beta),
        float(softplus_threshold),
        1e-6,
    )
    return output, h_state
