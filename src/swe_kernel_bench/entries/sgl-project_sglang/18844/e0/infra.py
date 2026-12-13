# Upstream legal notices.
# Copyright 2023-2024 SGLang Team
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

"""Workloads for in-place RoPE on q/k with a cos/sin cache.

Shapes, dtype and tensor construction follow the PR's own benchmark
(``python/sglang/jit_kernel/benchmark/bench_rope.py``): bfloat16 q/k of shape
``[batch, num_heads, ROPE_DIM]`` with ``ROPE_DIM = 128``, ``(num_qo_heads,
num_kv_heads)`` drawn from ``[(8, 1), (16, 2), (32, 8)]``, batch sizes
``2**n``, ``is_neox`` in ``{True, False}``, int64 positions drawn uniformly from
``[0, MAX_SEQ_LEN)`` and a float32 llama-style cos/sin cache of shape
``[MAX_SEQ_LEN, ROPE_DIM]``.
"""

from dataclasses import dataclass

import torch

MAX_SEQ_LEN = 131072
ROPE_BASE = 10000.0
ROPE_DIM = 128


@dataclass
class Workload:
    name: str
    batch_size: int
    num_qo_heads: int
    num_kv_heads: int
    rope_dim: int
    is_neox: bool


def _make(batch_size, heads, is_neox):
    qo, kv = heads
    neox = "neox" if is_neox else "interleave"
    return Workload(
        name=f"bs{batch_size}_q{qo}_k{kv}_d{ROPE_DIM}_{neox}",
        batch_size=batch_size,
        num_qo_heads=qo,
        num_kv_heads=kv,
        rope_dim=ROPE_DIM,
        is_neox=is_neox,
    )


# Head configurations and batch sizes taken from the PR benchmark's
# QK_HEAD_RANGE / BS_RANGE (a representative subset of 2**n, n in [0, 16)).
_HEAD_RANGE = [(8, 1), (16, 2), (32, 8)]
_BS_RANGE = [16, 256, 2048, 8192, 32768]

FULL_WORKLOADS = [
    _make(bs, heads, neox)
    for heads in _HEAD_RANGE
    for neox in (True, False)
    for bs in _BS_RANGE
]

QUICK_WORKLOADS = [
    _make(16, (16, 2), True),
    _make(2048, (8, 1), False),
    _make(32768, (32, 8), True),
]


def _create_cos_sin_cache(rotary_dim, max_position, base, device):
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
            / rotary_dim
        )
    )
    t = torch.arange(max_position, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    return torch.cat((cos, sin), dim=-1)


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    q = torch.randn(
        (workload.batch_size, workload.num_qo_heads, workload.rope_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    k = torch.randn(
        (workload.batch_size, workload.num_kv_heads, workload.rope_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    positions = torch.randint(
        MAX_SEQ_LEN, (workload.batch_size,), device=device, dtype=torch.int64
    )
    cos_sin_cache = _create_cos_sin_cache(
        workload.rope_dim, MAX_SEQ_LEN, ROPE_BASE, device
    )
    return {
        "q": q,
        "k": k,
        "cos_sin_cache": cos_sin_cache,
        "positions": positions,
        "is_neox": workload.is_neox,
        "rope_dim": workload.rope_dim,
    }
