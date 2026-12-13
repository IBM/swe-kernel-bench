# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads and input generation for the Qwen2-VL mrope forward pass.

Shapes follow the model/tp-size grid the upstream mrope benchmark sweeps
(Qwen2-VL-2B/7B/72B and Qwen2.5-VL-3B/7B/72B at tp 1/2/4/8) combined with its
token counts, plus the token counts used by the kernel test.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    num_heads: int
    num_kv_heads: int
    head_size: int
    max_position_embeddings: int
    rope_theta: float
    mrope_section: tuple
    dtype: torch.dtype = torch.bfloat16


# head_size = hidden_size // num_attention_heads = 128 for every Qwen2-VL /
# Qwen2.5-VL checkpoint in the sweep; mrope_section is [16, 24, 24] for all of
# them. num_heads / num_kv_heads are the per-rank counts at the given tp size
# (num_kv_heads = max(1, total_kv_heads // tp)).
_MROPE_SECTION = (16, 24, 24)

FULL_WORKLOADS = [
    # Qwen2-VL-7B-Instruct, tp=1 (28 q heads, 4 kv heads), max_position 32768.
    Workload("qwen2vl_7b_tp1_tokens11", num_tokens=11, num_heads=28,
             num_kv_heads=4, head_size=128, max_position_embeddings=32768,
             rope_theta=1000000.0, mrope_section=_MROPE_SECTION),
    Workload("qwen2vl_7b_tp1_tokens1024", num_tokens=1024, num_heads=28,
             num_kv_heads=4, head_size=128, max_position_embeddings=32768,
             rope_theta=1000000.0, mrope_section=_MROPE_SECTION),
    Workload("qwen2vl_7b_tp1_tokens8192", num_tokens=8192, num_heads=28,
             num_kv_heads=4, head_size=128, max_position_embeddings=32768,
             rope_theta=1000000.0, mrope_section=_MROPE_SECTION),
    # Qwen2-VL-2B-Instruct, tp=1 (12 q heads, 2 kv heads).
    Workload("qwen2vl_2b_tp1_tokens4096", num_tokens=4096, num_heads=12,
             num_kv_heads=2, head_size=128, max_position_embeddings=32768,
             rope_theta=1000000.0, mrope_section=_MROPE_SECTION),
    # Qwen2-VL-72B-Instruct, tp=2 (32 q heads, 4 kv heads).
    Workload("qwen2vl_72b_tp2_tokens4096", num_tokens=4096, num_heads=32,
             num_kv_heads=4, head_size=128, max_position_embeddings=32768,
             rope_theta=1000000.0, mrope_section=_MROPE_SECTION),
    # Qwen2.5-VL-72B-Instruct, tp=8 (8 q heads, 1 kv head), max_position 128000.
    Workload("qwen25vl_72b_tp8_tokens8192", num_tokens=8192, num_heads=8,
             num_kv_heads=1, head_size=128, max_position_embeddings=128000,
             rope_theta=1000000.0, mrope_section=_MROPE_SECTION),
    # Qwen2.5-VL-7B-Instruct, tp=1, largest token count in the sweep (2**17).
    Workload("qwen25vl_7b_tp1_tokens131072", num_tokens=131072, num_heads=28,
             num_kv_heads=4, head_size=128, max_position_embeddings=128000,
             rope_theta=1000000.0, mrope_section=_MROPE_SECTION),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[0],   # qwen2vl_7b_tp1_tokens11
    FULL_WORKLOADS[2],   # qwen2vl_7b_tp1_tokens8192
]


def _compute_cos_sin_cache(rotary_dim: int, max_position_embeddings: int,
                           base: float, dtype: torch.dtype,
                           device: str) -> torch.Tensor:
    """cos/sin cache of shape [max_position_embeddings, rotary_dim]."""
    inv_freq = 1.0 / (base**(torch.arange(
        0, rotary_dim, 2, dtype=torch.float, device=device) / rotary_dim))
    t = torch.arange(max_position_embeddings, dtype=torch.float, device=device)
    freqs = torch.einsum("i,j -> ij", t, inv_freq)
    cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache.to(dtype)


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    head_size = workload.head_size
    rotary_dim = head_size
    dtype = workload.dtype

    # mrope enlarges the cache to 4x max_position_embeddings, and positions are
    # drawn from [0, max_position_embeddings // 4) as the upstream benchmark and
    # test do, giving 2D (3, num_tokens) T/H/W positions.
    cache_max_position_num = workload.max_position_embeddings * 4
    cos_sin_cache = _compute_cos_sin_cache(rotary_dim, cache_max_position_num,
                                          workload.rope_theta, dtype, device)

    positions = torch.randint(0,
                              workload.max_position_embeddings // 4,
                              (3, workload.num_tokens),
                              device=device)
    query = torch.randn(workload.num_tokens,
                        workload.num_heads * head_size,
                        dtype=dtype,
                        device=device)
    key = torch.randn(workload.num_tokens,
                      workload.num_kv_heads * head_size,
                      dtype=dtype,
                      device=device)

    return {
        "positions": positions,
        "query": query,
        "key": key,
        "cos_sin_cache": cos_sin_cache,
        "mrope_section": list(workload.mrope_section),
        "head_size": head_size,
        "rotary_dim": rotary_dim,
        "is_neox_style": True,
    }
