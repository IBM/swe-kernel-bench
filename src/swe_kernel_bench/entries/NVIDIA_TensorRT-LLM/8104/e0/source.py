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

"""Helix (CP) attention output merge, reference implementation.

Merges the per-CP-rank attention outputs using the per-rank softmax statistics
(running max and sum of exponentials) as a sequence of eager tensor ops.
"""

import torch


def source_impl(*, gathered_o, gathered_stats, kv_lora_rank):
    """Reference implementation (libtorch)

    gathered_o:     [cp_size, num_tokens, num_heads * kv_lora_rank] (fp16/bf16)
    gathered_stats: [cp_size, num_tokens, num_heads, 2] (fp32; [..., 0] max, [..., 1] sum)
    returns:        [num_tokens, num_heads * kv_lora_rank] in gathered_o's dtype
    """
    # [cp_size, num_tokens, num_heads]
    global_max = gathered_stats[..., 0].max(dim=0, keepdim=True)[0]
    # [cp_size, num_tokens, num_heads]
    corrected_max = gathered_stats[..., 0] - global_max
    corrected_max_exp = torch.exp(corrected_max)
    corrected_sum = gathered_stats[..., 1] * corrected_max_exp
    global_sum = corrected_sum.sum(dim=0, keepdim=True)
    correction = (gathered_stats[..., 1] * corrected_max_exp / global_sum).unsqueeze(-1)
    # Cast gathered_o to float32 for computation, then cast output back at the end
    gathered_o_fp32 = gathered_o.to(torch.float32).view(*correction.shape[:-1], kv_lora_rank)
    corrected_o = gathered_o_fp32 * correction
    # [num_tokens, num_heads * kv_lora_rank]
    corrected_o = corrected_o.view(*gathered_o.shape[:-1], -1).sum(dim=0)
    return corrected_o.to(gathered_o.dtype)
