# Upstream legal notices.
# Copyright 2023-2024 SGLang Team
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

from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SOURCE = r"""
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <torch/extension.h>

namespace sglang_causal_conv3d_cat_pad {

namespace {

constexpr int kBlockSize = 256;

#define SGLANG_LDG(arg) __ldg(arg)

template <typename ET, int kVec>
__global__ void __launch_bounds__(kBlockSize) cat_pad_flat_kernel(
    const ET* __restrict__ x,
    const ET* __restrict__ cache,
    ET* __restrict__ out,
    int64_t total_vecs,
    int64_t channels,
    int64_t t_size,
    int64_t h_size,
    int64_t w_size,
    int64_t cache_t,
    int64_t out_t,
    int64_t out_h,
    int64_t out_w,
    int64_t pad_d_left,
    int64_t pad_h_top,
    int64_t pad_w_left) {
  union Pack {
    ET elem[kVec];
    uint4 raw;
  };

  const int64_t nthreads = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t vid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; vid < total_vecs; vid += nthreads) {
    int64_t base = vid * kVec;
    int64_t ow = base % out_w;
    int64_t tmp = base / out_w;
    int64_t oh = tmp % out_h;
    tmp /= out_h;
    int64_t od = tmp % out_t;
    tmp /= out_t;
    int64_t oc = tmp % channels;
    int64_t ob = tmp / channels;

    int64_t ih = oh - pad_h_top;
    int64_t src_t = od - pad_d_left;
    bool interior = ih >= 0 && ih < h_size && src_t >= 0 && src_t < cache_t + t_size;

    const ET* src = nullptr;
    if (interior) {
      if (src_t < cache_t) {
        src = cache + (((ob * channels + oc) * cache_t + src_t) * h_size + ih) * w_size;
      } else {
        src = x + (((ob * channels + oc) * t_size + (src_t - cache_t)) * h_size + ih) * w_size;
      }
    }

    Pack pack;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      ET value = ET(0);
      if (interior) {
        const int64_t iw = ow - pad_w_left;
        if (iw >= 0 && iw < w_size) {
          value = SGLANG_LDG(src + iw);
        }
      }
      pack.elem[i] = value;

      if (++ow == out_w) {
        ow = 0;
        if (++oh == out_h) {
          oh = 0;
          if (++od == out_t) {
            od = 0;
            if (++oc == channels) {
              oc = 0;
              ++ob;
            }
          }
        }
        ih = oh - pad_h_top;
        src_t = od - pad_d_left;
        interior = ih >= 0 && ih < h_size && src_t >= 0 && src_t < cache_t + t_size;
        if (interior) {
          if (src_t < cache_t) {
            src = cache + (((ob * channels + oc) * cache_t + src_t) * h_size + ih) * w_size;
          } else {
            src = x + (((ob * channels + oc) * t_size + (src_t - cache_t)) * h_size + ih) * w_size;
          }
        } else {
          src = nullptr;
        }
      }
    }

    reinterpret_cast<uint4*>(out)[vid] = pack.raw;
  }
}

inline int64_t div_ceil(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

template <typename ET, int kVec>
void launch_cat_pad_flat(
    const void* x,
    const void* cache,
    void* out,
    int64_t total,
    int64_t channels,
    int64_t t_size,
    int64_t h_size,
    int64_t w_size,
    int64_t cache_t,
    int64_t out_t,
    int64_t out_h,
    int64_t out_w,
    int64_t depth_left,
    int64_t pad_h_top,
    int64_t pad_w_left) {
  const int64_t total_vecs = total / kVec;
  const uint32_t grid = static_cast<uint32_t>(div_ceil(total_vecs, static_cast<int64_t>(kBlockSize)));
  cat_pad_flat_kernel<ET, kVec><<<grid, kBlockSize, 0, c10::cuda::getCurrentCUDAStream()>>>(
      static_cast<const ET*>(x),
      static_cast<const ET*>(cache),
      static_cast<ET*>(out),
      total_vecs,
      channels,
      t_size,
      h_size,
      w_size,
      cache_t,
      out_t,
      out_h,
      out_w,
      depth_left,
      pad_h_top,
      pad_w_left);
}

}  // namespace

void causal_conv3d_cat_pad(
    at::Tensor out,
    at::Tensor x,
    at::Tensor cache,
    int64_t pad_w_left,
    int64_t pad_w_right,
    int64_t pad_h_top,
    int64_t pad_h_bottom,
    int64_t pad_d_left,
    int64_t pad_d_right) {
  const int64_t bsz = x.size(0);
  const int64_t channels = x.size(1);
  const int64_t t_size = x.size(2);
  const int64_t h_size = x.size(3);
  const int64_t w_size = x.size(4);
  const int64_t cache_t = cache.size(2);
  const int64_t out_t = out.size(2);
  const int64_t out_h = out.size(3);
  const int64_t out_w = out.size(4);

  const int64_t depth_left = pad_d_left - cache_t;
  TORCH_CHECK(depth_left >= 0, "pad_d_left must be >= cache_t");
  TORCH_CHECK(pad_d_right == 0, "pad_d_right must be 0");
  TORCH_CHECK(pad_w_left == pad_w_right, "width padding must be symmetric");
  TORCH_CHECK(pad_h_top == pad_h_bottom, "height padding must be symmetric");
  TORCH_CHECK(out_t == t_size + cache_t + depth_left + pad_d_right, "out_t mismatch");
  TORCH_CHECK(out_h == h_size + pad_h_top + pad_h_bottom, "out_h mismatch");
  TORCH_CHECK(out_w == w_size + pad_w_left + pad_w_right, "out_w mismatch");

  const int64_t total = bsz * channels * out_t * out_h * out_w;
  if (total == 0) {
    return;
  }

  const int64_t elem_size = out.element_size();
  const int64_t kVecRt = 16 / elem_size;
  TORCH_CHECK(total % kVecRt == 0, "output element count must be divisible by vector width");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "output pointer must be 16-byte aligned");

  if (elem_size == 2) {
    constexpr int kVec = 16 / sizeof(uint16_t);
    launch_cat_pad_flat<uint16_t, kVec>(
        x.data_ptr(),
        cache.data_ptr(),
        out.data_ptr(),
        total,
        channels,
        t_size,
        h_size,
        w_size,
        cache_t,
        out_t,
        out_h,
        out_w,
        depth_left,
        pad_h_top,
        pad_w_left);
  } else {
    constexpr int kVec = 16 / sizeof(uint32_t);
    launch_cat_pad_flat<uint32_t, kVec>(
        x.data_ptr(),
        cache.data_ptr(),
        out.data_ptr(),
        total,
        channels,
        t_size,
        h_size,
        w_size,
        cache_t,
        out_t,
        out_h,
        out_w,
        depth_left,
        pad_h_top,
        pad_w_left);
  }
}

}  // namespace sglang_causal_conv3d_cat_pad
"""

_CPP_SOURCE = r"""
#include <ATen/ATen.h>
#include <cstdint>

namespace sglang_causal_conv3d_cat_pad {
void causal_conv3d_cat_pad(
    at::Tensor out,
    at::Tensor x,
    at::Tensor cache,
    int64_t pad_w_left,
    int64_t pad_w_right,
    int64_t pad_h_top,
    int64_t pad_h_bottom,
    int64_t pad_d_left,
    int64_t pad_d_right);
}

void causal_conv3d_cat_pad(
    at::Tensor out,
    at::Tensor x,
    at::Tensor cache,
    int64_t pad_w_left,
    int64_t pad_w_right,
    int64_t pad_h_top,
    int64_t pad_h_bottom,
    int64_t pad_d_left,
    int64_t pad_d_right) {
  sglang_causal_conv3d_cat_pad::causal_conv3d_cat_pad(
      out, x, cache, pad_w_left, pad_w_right, pad_h_top, pad_h_bottom, pad_d_left, pad_d_right);
}
"""

_MODULE = load_inline(
    name="sglang_diffusion_causal_conv3d_cat_pad",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["causal_conv3d_cat_pad"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


def optimized_impl(
    *,
    x: torch.Tensor,
    cache_x: torch.Tensor,
    padding: list[int] | tuple[int, ...],
) -> torch.Tensor:
    pad_w_left, pad_w_right, pad_h_top, pad_h_bottom, pad_d_left, pad_d_right = padding
    cache_t = cache_x.shape[2]
    depth_left = pad_d_left - cache_t
    out = torch.empty(
        (
            x.shape[0],
            x.shape[1],
            x.shape[2] + cache_t + depth_left + pad_d_right,
            x.shape[3] + pad_h_top + pad_h_bottom,
            x.shape[4] + pad_w_left + pad_w_right,
        ),
        device=x.device,
        dtype=x.dtype,
    )
    _MODULE.causal_conv3d_cat_pad(
        out,
        x,
        cache_x,
        pad_w_left,
        pad_w_right,
        pad_h_top,
        pad_h_bottom,
        pad_d_left,
        pad_d_right,
    )
    return out
