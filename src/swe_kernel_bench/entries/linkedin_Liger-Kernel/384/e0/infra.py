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

"""Workloads for Qwen2-VL M-RoPE.

Shapes/dtypes and the tensor construction are taken from the PR's own benchmark
(benchmark/scripts/benchmark_qwen2vl_mrope.py) and test
(test/transformers/test_qwen2vl_mrope.py).
"""

from dataclasses import dataclass, field
from typing import List

import torch


@dataclass
class Workload:
    name: str
    bsz: int
    seq_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    mrope_section: List[int] = field(default_factory=lambda: [16, 24, 24])
    dtype: torch.dtype = torch.bfloat16


def _bench_mrope_section(head_dim: int) -> List[int]:
    # benchmark/scripts/benchmark_qwen2vl_mrope.py
    mrope_section_hw = head_dim * 3 // 16
    return [head_dim // 2 - 2 * mrope_section_hw, mrope_section_hw, mrope_section_hw]


def _hidden_size_sweep() -> List[Workload]:
    # x_values = [32 * (2 ** i) for i in range(4, 10, 2)] -> 512, 2048, 8192
    # seq_len 2048, num_q_heads 32, num_kv_heads 8, bfloat16
    out = []
    for hidden_size in [32 * (2**i) for i in range(4, 10, 2)]:
        head_dim = hidden_size // 32
        out.append(
            Workload(
                name=f"H{hidden_size}_T2048_qh32_kvh8_bf16",
                bsz=1,
                seq_len=2048,
                num_q_heads=32,
                num_kv_heads=8,
                head_dim=head_dim,
                mrope_section=_bench_mrope_section(head_dim),
                dtype=torch.bfloat16,
            )
        )
    return out


def _seq_len_sweep() -> List[Workload]:
    # x_values = [2 ** i for i in range(10, 15)] -> 1024 .. 16384, hidden_size 8192
    head_dim = 8192 // 32
    out = []
    for seq_len in [2**i for i in range(10, 15)]:
        out.append(
            Workload(
                name=f"T{seq_len}_H8192_qh32_kvh8_bf16",
                bsz=1,
                seq_len=seq_len,
                num_q_heads=32,
                num_kv_heads=8,
                head_dim=head_dim,
                mrope_section=_bench_mrope_section(head_dim),
                dtype=torch.bfloat16,
            )
        )
    return out


# test/transformers/test_qwen2vl_mrope.py parametrizations
_TEST_WORKLOADS = [
    Workload(
        name="test_b2_T128_qh28_kvh4_hd128_fp32",
        bsz=2,
        seq_len=128,
        num_q_heads=28,
        num_kv_heads=4,
        head_dim=128,
        mrope_section=[16, 24, 24],
        dtype=torch.float32,
    ),
    Workload(
        name="test_b1_T131_qh12_kvh2_hd64_bf16",
        bsz=1,
        seq_len=131,
        num_q_heads=12,
        num_kv_heads=2,
        head_dim=64,
        mrope_section=[8, 12, 12],
        dtype=torch.bfloat16,
    ),
]

FULL_WORKLOADS = _hidden_size_sweep() + _seq_len_sweep() + _TEST_WORKLOADS

QUICK_WORKLOADS = [
    _TEST_WORKLOADS[0],
    _hidden_size_sweep()[1],
]


def _rotary_cos_sin(seq_len: int, head_dim: int, dtype, device: str):
    """Qwen2VLRotaryEmbedding(head_dim)(x, pos_ids) with
    pos_ids = torch.arange(seq_len * 3).view(3, 1, -1), as in the PR's test/benchmark."""
    base = 10000.0
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, head_dim, 2, device=device, dtype=torch.int64).float()
            / head_dim
        )
    )
    pos_ids = torch.arange(seq_len * 3, device=device, dtype=torch.long).view(3, 1, -1)
    inv_freq_expanded = (
        inv_freq[None, None, :, None].float().expand(3, pos_ids.shape[1], -1, 1)
    )
    pos_ids_expanded = pos_ids[:, :, None, :].float()
    freqs = (inv_freq_expanded @ pos_ids_expanded).transpose(2, 3)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()
    sin = emb.sin()
    return cos.to(dtype=dtype), sin.to(dtype=dtype)


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    bsz = workload.bsz
    seq_len = workload.seq_len
    head_dim = workload.head_dim
    dtype = workload.dtype

    # q/k are created as (bsz, seq_len, n_head, head_dim) then transposed to
    # (bsz, n_head, seq_len, head_dim) -- i.e. non-contiguous, as in the PR.
    q = torch.randn(
        (bsz, seq_len, workload.num_q_heads, head_dim), device=device, dtype=dtype
    ).transpose(1, 2)
    k = torch.randn(
        (bsz, seq_len, workload.num_kv_heads, head_dim), device=device, dtype=dtype
    ).transpose(1, 2)

    cos, sin = _rotary_cos_sin(seq_len, head_dim, dtype, device)

    # incoming gradients for the backward pass, as in the PR's benchmark ("full"
    # mode) and test: dq, dk = randn_like(q_out), randn_like(k_out)
    dq = torch.randn_like(q)
    dk = torch.randn_like(k)

    return {
        "q": q,
        "k": k,
        "cos": cos,
        "sin": sin,
        "dq": dq,
        "dk": dk,
        "mrope_section": list(workload.mrope_section),
    }
