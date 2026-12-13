# Upstream legal notices.
# Copyright (c) 2023 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# End upstream legal notices.

import torch
from torch.utils.cpp_extension import load_inline

_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <vector>

// int4b_t storage: one byte holding two packed 4-bit values.
struct int4b_t {
  using Storage = int8_t;
  Storage storage;

  operator int() const {
    // sign extend the low nibble
    return int(int8_t(storage << 4) >> 4);
  }
};

// In the mainloop, PRMT selects 1 byte from only 8 bytes so the sign bit is
// handled in an extra PRMT. Here the encodings of positive values and negative
// values are unified (except for the sign bit). For instance, 1 becomes 0b0111,
// which is the same encoding as -1 (0b1111).
static bool unified_encode_int4b(int4b_t const* block_in, int4b_t* block_out,
                                 const size_t block_size) {
  using StorageType = int4b_t::Storage;
  constexpr int pack = 8 * sizeof(StorageType) / 4;
  const size_t host_buf_size = block_size / pack;
  std::vector<StorageType> host_buf(host_buf_size);

  cudaMemcpy(host_buf.data(), (StorageType const*)block_in,
             host_buf_size * sizeof(StorageType), cudaMemcpyDeviceToHost);

  for (auto&& d : host_buf) {
    StorageType out = 0;
    StorageType mask = 0x0f;
    for (int i = 0; i < pack; i++) {
      int4b_t curr;
      curr.storage = (d >> (i * 4)) & 0x0f;
      switch (curr) {
        case 1: curr.storage = StorageType(0b0111); break;  // 2's complement
        case 2: curr.storage = StorageType(0b0110); break;  // 2's complement
        case 3: curr.storage = StorageType(0b0101); break;  // 2's complement
        case 4: curr.storage = StorageType(0b0100); break;  // 2's complement
        case 5: curr.storage = StorageType(0b0011); break;  // 2's complement
        case 6: curr.storage = StorageType(0b0010); break;  // 2's complement
        case 7: curr.storage = StorageType(0b0001); break;  // 2's complement
        default: break;
      }
      out |= (curr.storage << (4 * i)) & mask;
      mask <<= 4;
    }
    d = out;
  }

  cudaMemcpy((StorageType*)block_out, host_buf.data(),
             host_buf_size * sizeof(StorageType), cudaMemcpyHostToDevice);
  return true;
}

static int constexpr PackFactor = 8;  // 8 4-bit packed into int32

torch::Tensor encode_int4b(torch::Tensor const& B) {
  TORCH_CHECK(B.dtype() == torch::kInt32);
  TORCH_CHECK(B.dim() == 2);

  torch::Tensor B_packed = torch::empty_like(B);

  int k = B.size(0) * PackFactor;  // logical k
  int n = B.size(1);

  auto B_ptr = static_cast<int4b_t const*>(B.const_data_ptr());
  auto B_packed_ptr = static_cast<int4b_t*>(B_packed.data_ptr());

  unified_encode_int4b(B_ptr, B_packed_ptr, size_t(n) * size_t(k));

  return B_packed;
}
"""

_MOD = load_inline(
    name="w4a8_encode_int4b_host",
    cpp_sources=_CPP,
    functions=["encode_int4b"],
    extra_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


def source_impl(*, B):
    return _MOD.encode_int4b(B)
