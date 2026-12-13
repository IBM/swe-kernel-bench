# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# End upstream legal notices.

"""Unpack a tensor-core-tiled int4 weight and dequantize it to bfloat16."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SOURCE = r"""
#include <ATen/ATen.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/DeviceGuard.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <cuda_bf16.h>

template <typename U, typename V>
constexpr __host__ __device__ auto divUp(U a, V b) -> decltype(a + b) {
  static_assert(std::is_integral<U>::value && std::is_integral<V>::value, "");
  const uint64_t blocks = a / b + (a % b != 0);
  return blocks;
}
constexpr int32_t kWarpSize = 32;

// in size [ceil(n / 8)][ceil(k / (InnerKTiles * 16))][32][InnerKTiles / 2]
// out size [n][k]
template <int InnerKTiles>
__global__ void _unpack_int4_kernel(
    const at::PackedTensorAccessor32<int32_t, 4, at::RestrictPtrTraits> in,
    at::PackedTensorAccessor32<int32_t, 2, at::RestrictPtrTraits> out)
{
  constexpr int32_t kNTileSize = 8;
  constexpr int32_t kKTileSize = 16;

  auto kOuterTile = blockIdx.x;
  auto nTile = blockIdx.y;
  auto t = threadIdx.x;

  // n dimension that this lane loads from
  auto n0 = nTile * kNTileSize + (t / 4);

  // Only need 4 offsets since TC layout for single tile is 2x2
  // (2 pairs of 2 contiguous values)
  int32_t ks[4];

  auto pOut = &out[n0][0];

#pragma unroll
  for (int innerKTile = 0; innerKTile < InnerKTiles; innerKTile += 2) {
    // Offsets of innerTile0
    auto kBase0 = (kOuterTile * InnerKTiles + innerKTile) * kKTileSize;
    ks[0] = kBase0 + (t % 4) * 2;
    ks[1] = ks[0] + 8;

    // Offsets of innerTile1
    auto kBase1 = kBase0 + kKTileSize;
    ks[2] = kBase1 + (t % 4) * 2;
    ks[3] = ks[2] + 8;

    // inner k-tiles unpack two at a time
    int32_t pack = in[nTile][kOuterTile][t][innerKTile / 2];

    int32_t v[8];

    v[0] = pack & 0x0000000f;
    v[2] = (pack >> 4) & 0x0000000f;
    v[4] = (pack >> 8) & 0x0000000f;
    v[6] = (pack >> 12) & 0x0000000f;
    v[1] = (pack >> 16) & 0x0000000f;
    v[3] = (pack >> 20) & 0x0000000f;
    v[5] = (pack >> 24) & 0x0000000f;
    v[7] = (pack >> 28) & 0x0000000f;
    int2* v_i32x2 = reinterpret_cast<int2 *>(v);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      reinterpret_cast<int2 *>(&pOut[ks[i]])[0] = v_i32x2[i];
    }
  }
}

// output is [n][k] (int32 dtype)
// input is [n / 8][k / (InnerKTiles * 16)][32][innerKTiles / 2]
at::Tensor unpack_tensor_core_tiled_layout(
    const at::Tensor& packed_w,
    int64_t innerKTiles)
{
  c10::cuda::CUDAGuard g(packed_w.device());

  TORCH_CHECK(packed_w.dim() == 4);
  TORCH_CHECK(packed_w.dtype() == at::kInt);
  TORCH_CHECK(packed_w.is_contiguous());

  TORCH_CHECK(packed_w.size(2) == 32);
  TORCH_CHECK(packed_w.size(3) == innerKTiles / 2);
  TORCH_CHECK(innerKTiles == 2 || innerKTiles == 4 || innerKTiles == 8);

  int N = packed_w.size(0) * 8;
  int K = packed_w.size(1) * innerKTiles * 16;

  constexpr int32_t kNTileSize = 8;
  constexpr int32_t kKTileSize = 16;

  auto nTiles = divUp(N, kNTileSize);
  auto kSuperTiles = divUp(K, innerKTiles * kKTileSize);

  auto out = at::empty(
      {N, K},
      at::TensorOptions().dtype(at::kInt).device(packed_w.device()));

  auto stream = c10::cuda::getCurrentCUDAStream();
  dim3 grid(kSuperTiles, nTiles);

  if (innerKTiles == 2) {
    _unpack_int4_kernel<2><<<grid, kWarpSize, 0, stream>>>(
        packed_w.packed_accessor32<int32_t, 4, at::RestrictPtrTraits>(),
        out.packed_accessor32<int32_t, 2, at::RestrictPtrTraits>());
  } else if (innerKTiles == 4) {
    _unpack_int4_kernel<4><<<grid, kWarpSize, 0, stream>>>(
        packed_w.packed_accessor32<int32_t, 4, at::RestrictPtrTraits>(),
        out.packed_accessor32<int32_t, 2, at::RestrictPtrTraits>());
  } else if (innerKTiles == 8) {
    _unpack_int4_kernel<8><<<grid, kWarpSize, 0, stream>>>(
        packed_w.packed_accessor32<int32_t, 4, at::RestrictPtrTraits>(),
        out.packed_accessor32<int32_t, 2, at::RestrictPtrTraits>());
  }

  return out;
}
"""

_CPP_SOURCE = r"""
at::Tensor unpack_tensor_core_tiled_layout(const at::Tensor& packed_w, int64_t innerKTiles);
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="tensor_core_tiled_unpack_src",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["unpack_tensor_core_tiled_layout"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _MODULE


def _unpack_tinygemm_scales_and_zeros(scales_and_zeros):
    assert len(scales_and_zeros.shape) == 3 and scales_and_zeros.shape[2] == 2
    return torch.split(scales_and_zeros.transpose(0, 1), 1, 2)


def _groupwise_affine_dequantize_tensor_from_qparams(
    w_int4x8, scales, zeros, n_bit=4, groupsize=128
):
    # dequantize_affine with zero_point_domain=ZeroPointDomain.FLOAT
    assert w_int4x8.shape[-1] % groupsize == 0
    assert w_int4x8.dim() == 2
    quant_min, quant_max = 0, 2**n_bit - 1
    output_dtype = scales.dtype

    original_shape = w_int4x8.shape
    w = w_int4x8.view(original_shape[0], -1, groupsize)
    scale = scales.view(original_shape[0], -1, 1)
    zero_point = zeros.view(original_shape[0], -1, 1)

    mid_point = (quant_max + quant_min + 1) / 2
    dequant = w - mid_point
    dequant = dequant.to(output_dtype)
    dequant *= scale
    dequant += zero_point

    return dequant.view(original_shape).to(output_dtype)


def source_impl(*, packed_w, scales_and_zeros, group_size, inner_k_tiles):
    mod = _get_module()

    # Unpack the tensor-core-tiled packed weight back to the logical N x K layout
    unpacked = mod.unpack_tensor_core_tiled_layout(packed_w, inner_k_tiles)

    scales, zeros = _unpack_tinygemm_scales_and_zeros(scales_and_zeros)
    n = unpacked.shape[0]
    scales = scales.reshape(n, -1)
    zeros = zeros.reshape(n, -1)

    return _groupwise_affine_dequantize_tensor_from_qparams(
        unpacked, scales, zeros, n_bit=4, groupsize=group_size
    )
