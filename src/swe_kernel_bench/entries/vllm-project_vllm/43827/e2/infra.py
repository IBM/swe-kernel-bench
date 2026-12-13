# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the DeepSeek V4 sparse-attention full-cache KV store."""

from __future__ import annotations

from dataclasses import dataclass

import torch

HEAD_DIM = 512
ROPE_DIM = 64
RMS_EPS = 1e-6
FP8_MAX = 448.0
KV_BLOCK_SIZE = 64


@dataclass
class Workload:
    name: str
    stage: str          # "fused_c4" | "store_c128"
    compress_ratio: int
    num_tokens: int
    store_fp8: bool


FULL_WORKLOADS = [
    Workload("c4_fused_bf16_t8", stage="fused_c4", compress_ratio=4,
             num_tokens=8, store_fp8=False),
    Workload("c4_fused_fp8_t8", stage="fused_c4", compress_ratio=4,
             num_tokens=8, store_fp8=True),
    Workload("c4_fused_bf16_t32", stage="fused_c4", compress_ratio=4,
             num_tokens=32, store_fp8=False),
    Workload("c128_store_bf16_t8", stage="store_c128", compress_ratio=128,
             num_tokens=8, store_fp8=False),
    Workload("c128_store_fp8_t8", stage="store_c128", compress_ratio=128,
             num_tokens=8, store_fp8=True),
    Workload("c128_store_bf16_t32", stage="store_c128", compress_ratio=128,
             num_tokens=32, store_fp8=False),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[0],
    FULL_WORKLOADS[3],
]


def _compress_state_cache(
    state_cache: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    overlap: int,
    state_block_size: int,
    head_dim: int,
) -> torch.Tensor:
    """Softmax-weighted compress of the gathered state-cache rows (fp32)."""
    state_width = state_cache.shape[-1] // 2
    total = (1 + overlap) * compress_ratio
    rows = []
    for pos in positions.tolist():
        src = torch.arange(
            pos - total + 1, pos + 1, dtype=torch.int64, device=state_cache.device
        )
        valid = src >= 0
        idx = src.clamp(min=0)
        pages = block_table[0, idx // state_block_size]
        offsets = idx % state_block_size
        raw = state_cache[pages, offsets].float()
        if overlap:
            sw = state_width
            kv = torch.cat(
                [
                    raw[:compress_ratio, :head_dim],
                    raw[compress_ratio:, head_dim : 2 * head_dim],
                ]
            )
            scores = torch.cat(
                [
                    raw[:compress_ratio, sw : sw + head_dim],
                    raw[compress_ratio:, sw + head_dim : sw + 2 * head_dim],
                ]
            )
        else:
            kv = raw[:, :head_dim]
            scores = raw[:, state_width : state_width + head_dim]
        scores[~valid] = float("-inf")
        kv[~valid] = 0.0
        rows.append((kv * torch.softmax(scores, dim=0)).sum(dim=0))
    return torch.stack(rows)


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    compress_ratio = workload.compress_ratio
    num_tokens = workload.num_tokens
    store_fp8 = workload.store_fp8

    # C128 compress (Block8 kernel) uses state-cache block_size=8; C4 uses 16.
    state_block_size = 8 if compress_ratio == 128 else 16
    overlap = 1 if compress_ratio == 4 else 0
    coff = 1 + overlap

    num_pages = (compress_ratio * num_tokens - 1) // state_block_size + 2
    # The production CompressorStateCache is fp32.
    state_cache = torch.randn(
        num_pages,
        state_block_size,
        2 * coff * HEAD_DIM,
        dtype=torch.float32,
        device=device,
    )
    block_table = torch.arange(
        num_pages, dtype=torch.int32, device=device
    ).unsqueeze(0)
    token_to_req = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    positions = torch.arange(
        compress_ratio - 1,
        compress_ratio * num_tokens,
        compress_ratio,
        dtype=torch.int64,
        device=device,
    )
    rms_weight = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=device)
    cos_sin_cache = torch.randn(
        compress_ratio * num_tokens, ROPE_DIM, dtype=torch.float32, device=device
    )

    dtype = torch.float8_e4m3fn if store_fp8 else torch.bfloat16
    kv_n_blocks = (num_tokens + KV_BLOCK_SIZE - 1) // KV_BLOCK_SIZE + 1
    k_cache = torch.zeros(
        kv_n_blocks, KV_BLOCK_SIZE, HEAD_DIM, dtype=dtype, device=device
    )
    fp8_scale = torch.tensor(
        [0.5 if store_fp8 else 1.0], dtype=torch.float32, device=device
    )

    inputs = {
        "stage": workload.stage,
        "k_cache": k_cache,
        "positions": positions,
        "kv_slot_mapping": slot_mapping,
        "rms_weight": rms_weight,
        "cos_sin_cache": cos_sin_cache,
        "compress_ratio": compress_ratio,
        "overlap": overlap,
        "kv_block_size": KV_BLOCK_SIZE,
        "rope_dim": ROPE_DIM,
        "rms_eps": RMS_EPS,
        "fp8_max": FP8_MAX,
        "fp8_scale": fp8_scale,
        "store_fp8": store_fp8,
    }

    if workload.stage == "fused_c4":
        inputs.update(
            {
                "state_cache": state_cache,
                "block_table": block_table,
                "token_to_req": token_to_req,
                "state_block_size": state_block_size,
            }
        )
    else:
        # The C128 store stage consumes the fp32 compressed KV row produced by
        # the preceding compress stage.
        inputs["compressed_kv"] = _compress_state_cache(
            state_cache,
            block_table,
            positions,
            compress_ratio,
            overlap,
            state_block_size,
            HEAD_DIM,
        )

    return inputs
