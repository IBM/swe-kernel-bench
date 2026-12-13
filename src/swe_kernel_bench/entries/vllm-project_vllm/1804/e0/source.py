# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Per-sequence indexed matvec against a stacked weight tensor.

    y[i] += (x[i].unsqueeze(0)
             @ w_t_all[indicies[i], layer_idx, :, :].transpose(-1, -2)
             * scale).squeeze(0)
"""

import torch


def source_impl(*, y, x, w_t_all, indicies, layer_idx, scale):
    # `y` is accumulated into in place, so work on a private copy of it.
    y = y.clone()

    # Gather the per-sequence weight matrix: [B, feat_out, feat_in].
    w = torch.index_select(w_t_all[:, layer_idx, :, :], 0, indicies)

    # Batched matvec in float32, as the reference does.
    xi = x.to(torch.float32).unsqueeze(1)                # [B, 1, feat_in]
    wa = w.to(torch.float32).transpose(-1, -2)           # [B, feat_in, feat_out]
    s = torch.tensor(scale, dtype=torch.float32, device=x.device)
    tmp = torch.bmm(xi, wa).squeeze(1) * s               # [B, feat_out]

    y += tmp.to(y.dtype)
    return y
