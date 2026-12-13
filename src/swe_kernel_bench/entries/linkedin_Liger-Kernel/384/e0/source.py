# Upstream legal notices.
# Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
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

import torch


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """Applies Rotary Position Embedding with Multimodal Sections to the query and key tensors.

    q size: (bsz, n_q_head, seq_len, head_dim)
    k size: (bsz, n_kv_head, seq_len, head_dim)
    cos size: (3, 1, seq_len, head_dim)
    sin size: (3, 1, seq_len, head_dim)
    mrope_section: channel split for the temporal, height and width sections.
    """
    mrope_section = mrope_section * 2
    cos = torch.cat(
        [m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1
    ).unsqueeze(unsqueeze_dim)
    sin = torch.cat(
        [m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1
    ).unsqueeze(unsqueeze_dim)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def source_impl(*, q, k, cos, sin, dq, dk, mrope_section, unsqueeze_dim=1):
    with torch.enable_grad():
        q_in = q.clone().requires_grad_(True)
        k_in = k.clone().requires_grad_(True)

        q_out, k_out = apply_multimodal_rotary_pos_emb(
            q_in, k_in, cos, sin, mrope_section, unsqueeze_dim
        )

    q_grad, k_grad = torch.autograd.grad(
        (q_out, k_out), (q_in, k_in), (dq.clone(), dk.clone()), allow_unused=True
    )
    return q_out, k_out, q_grad, k_grad
