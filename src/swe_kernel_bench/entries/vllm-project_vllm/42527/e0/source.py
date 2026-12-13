# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

# BEFORE: high-level PyTorch elementwise packing expression.
import torch


def source_impl(*, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
    """
    Pack topk_ids and topk_weights into a single int32 tensor.
    Format: (expert_id << 16) | weight_bf16.view(int16)
    """
    return (topk_ids.to(torch.int32) << 16) | topk_weights.to(torch.bfloat16).view(
        torch.int16
    )
