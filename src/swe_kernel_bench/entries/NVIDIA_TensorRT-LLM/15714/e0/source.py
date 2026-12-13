# Upstream legal notices.
# Copyright (c) 2020-2023, NVIDIA CORPORATION.  All rights reserved.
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
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

"""Unswizzled MXFP4 weight dequantization.

Scalar host implementation: a single-threaded loop over the packed bytes of the
weight tensor, splitting each byte into two e2m1 nibbles, looking each up in a
16-entry fp4 table and scaling it by the corresponding e8m0 block scale.
"""

import torch
from torch.utils.cpp_extension import load_inline


CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cmath>
#include <cstdint>

#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

// e8m0: the byte is a biased power-of-two exponent, decoding to 2^(e - 127).
// 0xFF is the NaN encoding.
static inline float decode_e8m0(uint8_t e)
{
    if (e == 0xFF)
    {
        return std::nanf("");
    }
    return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

at::Tensor mxfp4_dequantize_unswizzled(at::Tensor weight, at::Tensor scale, int64_t group_size)
{
    // weight (n, k / 2)
    // scale (n, k / group_size)

    TORCH_CHECK(weight.is_cpu(), "weight must be a CPU tensor");
    TORCH_CHECK(scale.is_cpu(), "scale must be a CPU tensor");
    CHECK_CONTIGUOUS(weight);
    CHECK_CONTIGUOUS(scale);
    TORCH_CHECK(weight.numel() != 0, "weight should not be empty tensor");
    TORCH_CHECK(weight.dtype() == torch::kUInt8, "Weight must be a packed int8 tensor");
    TORCH_CHECK(scale.dtype() == torch::kUInt8, "Scale must be a int8 tensor");

    TORCH_CHECK(weight.size(0) == scale.size(0))
    TORCH_CHECK(weight.size(1) * 2 == scale.size(1) * group_size)

    uint8_t* weight_packed_ptr = weight.data_ptr<uint8_t>();
    uint8_t* scale_ptr = scale.data_ptr<uint8_t>();

    int const n = weight.size(0);
    int const k = weight.size(1) * 2;

    at::Tensor dequant_weight
        = torch::empty({n, k}, torch::dtype(torch::kFloat).device(torch::kCPU).requires_grad(false));
    float* dequant_weight_ptr = dequant_weight.data_ptr<float>();

    float fp4_lut[] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};

    for (int packed_idx = 0; packed_idx < weight.numel(); ++packed_idx)
    {
        int8_t weight_packed_data = weight_packed_ptr[packed_idx];

        uint8_t weight_low_ = weight_packed_data & 0xF;
        uint8_t weight_high_ = (weight_packed_data & 0xF0) >> 4;

        float weight_low = fp4_lut[weight_low_];
        float weight_high = fp4_lut[weight_high_];

        int scale_n_idx = packed_idx / (k / 2);
        int scale_k_idx = ((packed_idx * 2) % k) / group_size;

        float scale_ = decode_e8m0(scale_ptr[scale_n_idx * scale.size(1) + scale_k_idx]);

        dequant_weight_ptr[2 * packed_idx] = weight_low * scale_;
        dequant_weight_ptr[2 * packed_idx + 1] = weight_high * scale_;
    }

    return dequant_weight;
}
"""


_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="mxfp4_dequant_unswizzled_cpu_ref",
            cpp_sources=CPP_SOURCE,
            functions=["mxfp4_dequantize_unswizzled"],
            extra_cflags=["-O3"],
            verbose=False,
        )
    return _MODULE


def source_impl(*, weight: torch.Tensor, scale: torch.Tensor, group_size: int) -> torch.Tensor:
    """Dequantize a packed MXFP4 weight (n, k/2) into (n, k) float32.

    Runs the scalar host loop; inputs are brought to the host and the result is
    returned on the device the weight came from.
    """
    device = weight.device
    out = _get_module().mxfp4_dequantize_unswizzled(
        weight.cpu().contiguous(), scale.cpu().contiguous(), group_size
    )
    return out.to(device)
