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

from typing import Tuple

import torch


def source_impl(
    *,
    router_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    num_routed_experts: int,
    num_fused_shared_experts: int,
    routed_scaling_factor: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    topk = tid2eid.size(1) + num_fused_shared_experts

    scores = torch.nn.functional.softplus(router_logits).sqrt()

    num_token = scores.shape[0]

    topk_ids = torch.zeros((num_token, topk), dtype=torch.int32, device=scores.device)
    topk_weights = torch.zeros(
        (num_token, topk), dtype=scores.dtype, device=scores.device
    )

    if num_fused_shared_experts == 1:
        # Hash MoE: get routed expert IDs and weights
        topk_ids[:, :-1] = tid2eid[input_ids]
        topk_weights[:, :-1] = scores.gather(1, topk_ids[:, :-1].long())

        topk_weights[:, :-1] /= topk_weights[:, :-1].sum(dim=-1, keepdim=True)

        topk_ids[:, -1] = torch.randint(
            low=num_routed_experts,
            high=num_routed_experts + num_fused_shared_experts,
            size=(num_token,),
            dtype=topk_ids.dtype,
            device=topk_ids.device,
        )

        # don't apply routed scaling factor here
        topk_weights[:, -1] = topk_weights[:, :-1].sum(dim=-1) / routed_scaling_factor
    else:
        topk_ids[:, :] = tid2eid[input_ids]
        topk_weights[:, :] = scores.gather(1, topk_ids[:, :].long())
        topk_weights[:, :] /= topk_weights[:, :].sum(dim=-1, keepdim=True)

    return topk_weights, topk_ids
