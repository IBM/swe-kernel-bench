# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Per-sequence reference for the LoRA up-projection stage."""

import torch


def source_impl(*, y, x, w_t_all, indicies, layer_idx, scale):
    """y[i] += (x[i].unsqueeze(0) @ w_t_all[indicies[i], layer_idx].T * scale).squeeze(0)"""
    y_final = y.clone()
    bs = x.shape[0]
    s = torch.tensor(scale, dtype=torch.float32, device=x.device)
    for i, lora_idx in zip(range(bs), indicies.cpu().tolist()):
        tmp = x[i].unsqueeze(0).to(torch.float32)
        wb = w_t_all[lora_idx, layer_idx].transpose(-1, -2).to(torch.float32)
        y_final[i] += (tmp @ wb).squeeze(0) * s
    return y_final
