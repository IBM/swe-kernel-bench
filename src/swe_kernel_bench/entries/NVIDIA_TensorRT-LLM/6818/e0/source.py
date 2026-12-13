# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# End upstream legal notices.

"""MoE default routing: softmax over experts followed by a top-K selection."""

import torch


def source_impl(*, router_logits: torch.Tensor, top_k: int):
    topk_values, topk_indices = torch.topk(torch.nn.functional.softmax(
        router_logits.float(), dim=-1),
                                           k=top_k,
                                           dim=-1)
    return topk_indices.to(torch.int32), topk_values
