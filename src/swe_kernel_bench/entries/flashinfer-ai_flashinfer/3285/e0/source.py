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

"""mHC post mapping, HC=4."""

import torch


def source_impl(
    *,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    post = post_layer_mix
    if post.ndim == residual.ndim - 1:
        post = post.unsqueeze(-1)
    mixed_residual = torch.einsum(
        "...ij,...ih->...jh", comb_res_mix.float(), residual.float()
    )
    return (x.float().unsqueeze(-2) * post.float() + mixed_residual).bfloat16()
