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

"""mHC pre-map big-fuse finalize, HC=4."""

import torch


def _sinkhorn_normalize(
    x: torch.Tensor,
    repeat: int,
    eps: float,
) -> torch.Tensor:
    x = x.softmax(dim=-1) + eps
    x = x / (x.sum(dim=-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        x = x / (x.sum(dim=-1, keepdim=True) + eps)
        x = x / (x.sum(dim=-2, keepdim=True) + eps)
    return x


def source_impl(
    *,
    dot_mix: torch.Tensor,
    sqrsum: torch.Tensor,
    residual: torch.Tensor,
    mhc_scale: torch.Tensor,
    mhc_base: torch.Tensor,
    k: int,
    num_splits: int,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_sinkhorn_eps: float,
    mhc_post_mult_value: float,
    sinkhorn_repeat: int,
):
    if dot_mix.ndim == residual.ndim:
        dot_mix = dot_mix.sum(dim=0)
        sqrsum = sqrsum.sum(dim=0)

    hc = residual.shape[-2]
    rstd = torch.rsqrt(sqrsum.float().unsqueeze(-1) / float(k) + rms_eps)
    mixes = dot_mix.float() * rstd

    pre_logits = mixes[..., :hc] * mhc_scale[0] + mhc_base[:hc]
    post_logits = mixes[..., hc : 2 * hc] * mhc_scale[1] + mhc_base[hc : 2 * hc]
    comb_logits = mixes[..., 2 * hc :] * mhc_scale[2] + mhc_base[2 * hc :]

    pre_mix = torch.sigmoid(pre_logits).unsqueeze(-1) + mhc_pre_eps
    post_mix = (torch.sigmoid(post_logits) * mhc_post_mult_value).unsqueeze(-1)
    comb_mix = comb_logits.view(*residual.shape[:-2], hc, hc)
    comb_mix = _sinkhorn_normalize(comb_mix, sinkhorn_repeat, mhc_sinkhorn_eps)
    layer_input = (pre_mix * residual.float()).sum(dim=-2).bfloat16()
    return post_mix, comb_mix, layer_input
