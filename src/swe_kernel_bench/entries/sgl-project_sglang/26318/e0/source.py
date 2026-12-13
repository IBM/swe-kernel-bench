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

"""Pack Q/K/V at the valid mask positions using PyTorch index_select."""

from __future__ import annotations

import torch


def source_impl(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, seq = q.shape[:2]
    flat = lambda t: t.reshape(bs * seq, *t.shape[2:])
    return (
        flat(q).index_select(0, indices),
        flat(k).index_select(0, indices),
        flat(v).index_select(0, indices),
    )
