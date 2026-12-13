# Upstream legal notices.
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Column-wise MXFP8 scale_inv unswizzle reference.

Scalar host-side implementation that walks the compact (m, k) scaling-factor index space,
computes the position of each element inside the 128x4 interleaved scaling-factor tile
layout, and gathers it into the compact column-major output.
"""

import torch
from torch.utils.cpp_extension import load_inline


CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cstdint>
#include <cstddef>

template <int SF_TILE_DIM_M, int SF_TILE_DIM_K, bool row_scaling>
void compute_ref_unswizzle(const uint8_t *h_input, uint8_t *h_output,
                           const size_t M, const size_t K) {

  constexpr int NEW_SF_TILE_DIM_M = SF_TILE_DIM_M / 4;
  constexpr int NEW_SF_TILE_DIM_K = SF_TILE_DIM_K * 4;
  constexpr int SF_TILE_SIZE = SF_TILE_DIM_M * SF_TILE_DIM_K;

  for (int m = 0; m < M; m++) {
    for (int k = 0; k < K; k++) {

      int tile_id_m = m / SF_TILE_DIM_M;
      int tile_id_k = k / SF_TILE_DIM_K;
      int m_in_tile = m % SF_TILE_DIM_M;
      int k_in_tile = k % SF_TILE_DIM_K;

      int row_in_new_tile = m_in_tile % NEW_SF_TILE_DIM_M;
      int col_in_new_tile = m_in_tile / NEW_SF_TILE_DIM_M * SF_TILE_DIM_K + k_in_tile;

      int tile_input_ptr = tile_id_m * SF_TILE_DIM_M * K + tile_id_k * SF_TILE_SIZE;
      int in_index = tile_input_ptr + row_in_new_tile * NEW_SF_TILE_DIM_K + col_in_new_tile;
      if constexpr(row_scaling)
        h_output[k + m * K] = h_input[in_index];
      else
        h_output[k * M + m] = h_input[in_index];
    }
  }
}

at::Tensor unswizzle_col_scaling_ref(at::Tensor swizzled, int64_t M, int64_t K) {
  TORCH_CHECK(swizzled.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(swizzled.scalar_type() == at::kByte, "input must be uint8");
  auto input_cpu = swizzled.to(at::kCPU).contiguous();
  auto output_cpu = at::empty({M * K}, input_cpu.options());
  compute_ref_unswizzle<128, 4, /*row_scaling=*/false>(
      input_cpu.data_ptr<uint8_t>(), output_cpu.data_ptr<uint8_t>(),
      static_cast<size_t>(M), static_cast<size_t>(K));
  return output_cpu.to(swizzled.device());
}
"""


_MODULE = load_inline(
    name="unswizzle_col_scaling_ref_cpu",
    cpp_sources=CPP_SOURCE,
    functions=["unswizzle_col_scaling_ref"],
    extra_cflags=["-O3"],
    verbose=False,
)


def source_impl(*, swizzled: torch.Tensor, M: int, K: int) -> torch.Tensor:
    """Unswizzle a column-wise MXFP8 scale_inv buffer into compact column-major order.

    Parameters
    ----------
    swizzled : Tensor [M * K], uint8
        Scaling factors in the GEMM interleaved 128x4-tile layout.
    M : int
        Padded row extent of the scaling-factor matrix (multiple of 128).
    K : int
        Padded column extent of the scaling-factor matrix (multiple of 4).

    Returns
    -------
    Tensor [M * K], uint8
        Compact column-major scaling factors, i.e. element (m, k) at index ``k * M + m``.
    """
    return _MODULE.unswizzle_col_scaling_ref(swizzled.contiguous(), M, K)
