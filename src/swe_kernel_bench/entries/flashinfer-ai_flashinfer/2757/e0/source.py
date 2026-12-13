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

"""Dequantization of NVFP4 packed KV cache data with linear block scale layout."""

import torch

E2M1_LUT = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def source_impl(
    *,
    fp4_data: torch.Tensor,
    block_scales: torch.Tensor,
    global_scale: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    M, K_packed = fp4_data.shape
    K = K_packed * 2

    global_scale_val = global_scale.reshape(())

    lut = torch.tensor(E2M1_LUT, dtype=torch.float32)

    # Unpack FP4 nibbles: [M, K_packed] -> lo/hi [M, K_packed]
    fp4_bytes = fp4_data.cpu().to(torch.int32)
    fp4_lo = fp4_bytes & 0xF
    fp4_hi = (fp4_bytes >> 4) & 0xF

    # Interleave lo/hi to get [M, K] indices
    indices = torch.stack([fp4_lo, fp4_hi], dim=-1).reshape(M, K)
    values = lut[indices]

    # Convert block scales from FP8 E4M3 bytes to float: [M, K/16]
    scale_floats = block_scales.cpu().view(torch.float8_e4m3fn).float()

    # Expand scales to match each element: each scale covers 16 elements
    # [M, K/16] -> [M, K/16, 1] -> [M, K/16, 16] -> [M, K]
    scale_expanded = scale_floats.unsqueeze(-1).expand(M, K // 16, 16).reshape(M, K)

    output = values * scale_expanded * global_scale_val.cpu()
    return output.to(output_dtype).to(fp4_data.device)
