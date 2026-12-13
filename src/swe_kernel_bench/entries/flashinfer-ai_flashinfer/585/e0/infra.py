# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# top-level folder for each specific model found within the models/ directory at
# the top-level of this source tree.
#
# End upstream legal notices.

"""Workloads for RoPE with a precomputed fp32 cos/sin cache."""

import math
from dataclasses import dataclass

import torch

MAX_SEQ_LEN = 4096


@dataclass
class Workload:
    name: str
    batch_size: int
    qkv_len: int
    num_qo_heads: int
    num_kv_heads: int
    offset: int
    head_dim: int
    llama_version: str = "llama"
    interleave: bool = False


FULL_WORKLOADS = [
    Workload("b1_l1_hq8_hk8_off0_d128", 1, 1, 8, 8, 0, 128),
    Workload("b19_l19_hq8_hk8_off15_d64", 19, 19, 8, 8, 15, 64),
    Workload("b99_l19_hq16_hk8_off99_d256", 99, 19, 16, 8, 99, 256, "llama31"),
    Workload("b99_l204_hq16_hk8_off0_d128", 99, 204, 16, 8, 0, 128),
    Workload("b989_l4_hq16_hk8_off99_d128", 989, 4, 16, 8, 99, 128),
    Workload("b989_l204_hq16_hk8_off0_d128_llama31", 989, 204, 16, 8, 0, 128, "llama31"),
]

QUICK_WORKLOADS = [
    Workload("b19_l19_hq8_hk8_off15_d64", 19, 19, 8, 8, 15, 64),
    Workload("b99_l19_hq16_hk8_off99_d256", 99, 19, 16, 8, 99, 256, "llama31"),
]


def _apply_scaling(freqs: torch.Tensor) -> torch.Tensor:
    scale_factor = 8
    low_freq_factor = 1
    high_freq_factor = 4
    old_context_len = 8192  # original llama3 length

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor
    new_freqs = []
    for freq in freqs:
        wavelen = 2 * math.pi / freq
        if wavelen < high_freq_wavelen:
            new_freqs.append(freq)
        elif wavelen > low_freq_wavelen:
            new_freqs.append(freq / scale_factor)
        else:
            assert low_freq_wavelen != high_freq_wavelen
            smooth = (old_context_len / wavelen - low_freq_factor) / (
                high_freq_factor - low_freq_factor
            )
            new_freqs.append((1 - smooth) * freq / scale_factor + smooth * freq)
    return torch.tensor(new_freqs, dtype=freqs.dtype, device=freqs.device)


def _generate_cos_sin_f32_cache(max_seq_len, head_dim, theta=1e4, use_scaled=False):
    position = torch.arange(max_seq_len).float().unsqueeze(1)
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.cat([freqs, freqs], dim=-1).contiguous()
    if use_scaled:
        freqs = _apply_scaling(freqs)
    args = position * freqs
    sin_cache = torch.sin(args)
    cos_cache = torch.cos(args)
    return cos_cache, sin_cache


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    nnz = workload.batch_size * workload.qkv_len
    num_qo_heads = workload.num_qo_heads
    num_kv_heads = workload.num_kv_heads
    head_dim = workload.head_dim

    qkv_packed = torch.randn(
        nnz,
        (num_qo_heads + 2 * num_kv_heads) * head_dim,
        dtype=torch.float16,
        device=device,
    )
    q = qkv_packed[:, : num_qo_heads * head_dim].reshape(nnz, num_qo_heads, head_dim)
    k = qkv_packed[
        :, num_qo_heads * head_dim : (num_qo_heads + num_kv_heads) * head_dim
    ].reshape(nnz, num_kv_heads, head_dim)
    pos_ids = torch.cat(
        [
            torch.arange(
                workload.offset, workload.qkv_len + workload.offset, dtype=torch.int32
            )
            for _ in range(workload.batch_size)
        ]
    ).to(device)

    if workload.llama_version == "llama":
        cos_cache, sin_cache = _generate_cos_sin_f32_cache(
            MAX_SEQ_LEN, head_dim, theta=1e4
        )
    else:
        cos_cache, sin_cache = _generate_cos_sin_f32_cache(
            MAX_SEQ_LEN, head_dim, theta=5e5, use_scaled=True
        )
    cos_cache = cos_cache.to(device)
    sin_cache = sin_cache.to(device)

    return {
        "q": q,
        "k": k,
        "cos_cache": cos_cache,
        "sin_cache": sin_cache,
        "pos_ids": pos_ids,
        "interleave": workload.interleave,
    }
