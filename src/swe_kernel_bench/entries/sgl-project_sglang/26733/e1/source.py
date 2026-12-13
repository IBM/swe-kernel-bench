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

import torch


def source_impl(
    *,
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    input_dtype = x.dtype
    x = x * torch.nn.functional.silu(gate.to(torch.float32))

    *prefix_dims, hidden_dim = x.shape
    group_count = hidden_dim // group_size
    x_grouped = x.view(*prefix_dims, group_count, group_size)
    variance = x_grouped.pow(2).mean(-1, keepdim=True)
    x_grouped = x_grouped * torch.rsqrt(variance + eps)
    x = x_grouped.view(*prefix_dims, hidden_dim)

    return weight * x.to(input_dtype)
