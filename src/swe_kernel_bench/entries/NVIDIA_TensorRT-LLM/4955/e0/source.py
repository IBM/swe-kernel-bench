# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# End upstream legal notices.

import torch


def source_impl(*, router_logits: torch.Tensor, top_k: int):
    topk_values, topk_indices = torch.topk(router_logits, k=top_k, dim=-1)
    return topk_indices.to(torch.int32), torch.nn.functional.softmax(
        topk_values.float(), dim=-1)
