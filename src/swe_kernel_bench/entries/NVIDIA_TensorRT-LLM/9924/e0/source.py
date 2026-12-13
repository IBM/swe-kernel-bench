# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Helix post-processing (cp_dim=2 layout) in PyTorch."""

import torch


def source_impl(
    *,
    gathered_o: torch.Tensor,
    gathered_stats: torch.Tensor,
    scale: float,
    cp_dim: int = 2,
) -> torch.Tensor:
    """Combine per-cp-rank attention partials using their log-sum-exp stats.

    Args:
        gathered_o: [num_tokens, num_heads, cp_size, kv_lora_rank], half/bfloat16
        gathered_stats: [num_tokens, num_heads, cp_size, 2], float32
        scale: output scale factor
        cp_dim: dimension holding the cp ranks (2)

    Returns:
        [num_tokens, num_heads * kv_lora_rank] with gathered_o's dtype.
    """
    assert cp_dim == 2

    # [num_tokens, num_heads, cp_size]
    global_max = gathered_stats[..., 0].max(dim=-1, keepdim=True)[0]
    corrected_max = gathered_stats[..., 0] - global_max
    corrected_max_exp = torch.exp(corrected_max)
    corrected_sum = gathered_stats[..., 1] * corrected_max_exp
    global_sum = corrected_sum.sum(dim=-1, keepdim=True)
    correction = (gathered_stats[..., 1] * corrected_max_exp / global_sum).unsqueeze(-1)
    gathered_o_fp32 = gathered_o.to(torch.float32)
    corrected_o = gathered_o_fp32 * correction
    # Sum over cp_size dimension (dim=2), result: [num_tokens, num_heads, kv_lora_rank]
    corrected_o = corrected_o.sum(dim=2)
    # Reshape to [num_tokens, num_heads * kv_lora_rank]
    corrected_o = corrected_o.view(corrected_o.shape[0], -1)

    return corrected_o.to(gathered_o.dtype) * scale
