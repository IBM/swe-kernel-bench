# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Compress -> RMSNorm -> GPT-J RoPE -> bf16/fp8 store reference (PyTorch)."""

from __future__ import annotations

import torch


def _rope_gptj(normed: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
               nope_dim: int, rope_dim: int) -> torch.Tensor:
    nope, rope = normed.split([nope_dim, rope_dim])
    rope = torch.stack(
        [rope[0::2] * cos - rope[1::2] * sin, rope[1::2] * cos + rope[0::2] * sin],
        dim=-1,
    ).reshape(rope_dim)
    return torch.cat([nope, rope])


def source_impl(
    *,
    stage: str,
    k_cache: torch.Tensor,
    positions: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    rms_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    compress_ratio: int,
    overlap: int,
    kv_block_size: int,
    rope_dim: int,
    rms_eps: float,
    fp8_max: float,
    fp8_scale: torch.Tensor,
    store_fp8: bool,
    state_cache: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
    state_block_size: int = 0,
    compressed_kv: torch.Tensor | None = None,
) -> torch.Tensor:
    head_dim = rms_weight.shape[0]
    nope_dim = head_dim - rope_dim
    device = k_cache.device

    results = []
    if stage == "fused_c4":
        state_width = state_cache.shape[-1] // 2
        total = (1 + overlap) * compress_ratio
        for pos in positions.tolist():
            src = torch.arange(
                pos - total + 1, pos + 1, dtype=torch.int64, device=device
            )
            valid = src >= 0
            idx = src.clamp(min=0)
            pages = block_table[0, idx // state_block_size]
            offsets = idx % state_block_size
            raw = state_cache[pages, offsets].float()

            if overlap:
                sw = state_width
                g0_kv = raw[:compress_ratio, :head_dim]
                g1_kv = raw[compress_ratio:, head_dim : 2 * head_dim]
                g0_scores = raw[:compress_ratio, sw : sw + head_dim]
                g1_scores = raw[compress_ratio:, sw + head_dim : sw + 2 * head_dim]
                kv = torch.cat([g0_kv, g1_kv])
                scores = torch.cat([g0_scores, g1_scores])
            else:
                kv = raw[:, :head_dim]
                scores = raw[:, state_width : state_width + head_dim]

            scores[~valid] = float("-inf")
            kv[~valid] = 0.0
            weights = torch.softmax(scores, dim=0)
            compressed = (kv * weights).sum(dim=0)
            var = (compressed * compressed).mean()
            normed = compressed * torch.rsqrt(var + rms_eps) * rms_weight.float()
            compressed_pos = (pos // compress_ratio) * compress_ratio
            cos, sin = cos_sin_cache[compressed_pos].float().chunk(2)
            results.append(_rope_gptj(normed, cos, sin, nope_dim, rope_dim))
    else:
        for token_idx, pos in enumerate(positions.tolist()):
            compressed = compressed_kv[token_idx].float()
            var = (compressed * compressed).mean()
            normed = compressed * torch.rsqrt(var + rms_eps) * rms_weight.float()
            compressed_pos = (pos // compress_ratio) * compress_ratio
            cos, sin = cos_sin_cache[compressed_pos].float().chunk(2)
            results.append(_rope_gptj(normed, cos, sin, nope_dim, rope_dim))

    result = torch.stack(results).to(torch.bfloat16)

    if store_fp8:
        row = torch.clamp(result.float() / fp8_scale, -fp8_max, fp8_max).to(
            torch.float8_e4m3fn
        )
    else:
        row = result

    slots = kv_slot_mapping.to(torch.int64)
    k_cache[slots // kv_block_size, slots % kv_block_size] = row
    return k_cache
