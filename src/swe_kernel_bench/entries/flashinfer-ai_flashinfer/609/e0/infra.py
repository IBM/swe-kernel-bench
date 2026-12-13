# Upstream legal notices.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# top-level folder for each specific model found within the models/ directory at
# the top-level of this source tree.
#
# End upstream legal notices.

"""Workload definitions for RoPE-with-pos_ids (Llama 3.1 scaled variant)."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    append_len: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    partial_rotary_factor: float = 1.0


# Shapes follow benchmarks/bench_rope.py (batch sizes 1/19/99/128, append_len
# 1/128/1024, num_qo_heads=32, num_kv_heads=8, head_dim=128, fp16) and the
# head_dim / partial_rotary_factor axes exercised by tests/test_rope.py.
FULL_WORKLOADS = [
    # decode: append_len == 1, the low-nnz regime
    Workload("decode_b1_h32_8_d128", 1, 1, 32, 8, 128),
    Workload("decode_b19_h32_8_d128", 19, 1, 32, 8, 128),
    Workload("decode_b99_h32_8_d128", 99, 1, 32, 8, 128),
    Workload("decode_b128_h32_8_d128", 128, 1, 32, 8, 128),
    Workload("decode_b128_h32_8_d64", 128, 1, 32, 8, 64),
    Workload("decode_b128_h32_8_d256", 128, 1, 32, 8, 256),
    Workload("decode_b128_h32_8_d128_partial50", 128, 1, 32, 8, 128, 0.5),
    # append / prefill
    Workload("append_b1_l128_h32_8_d128", 1, 128, 32, 8, 128),
    Workload("append_b19_l128_h32_8_d128", 19, 128, 32, 8, 128),
    Workload("prefill_b1_l1024_h32_8_d128", 1, 1024, 32, 8, 128),
    Workload("prefill_b128_l1024_h32_8_d128", 128, 1024, 32, 8, 128),
]

QUICK_WORKLOADS = [
    Workload("decode_b19_h32_8_d128", 19, 1, 32, 8, 128),
    Workload("decode_b128_h32_8_d128_partial50", 128, 1, 32, 8, 128, 0.5),
    Workload("append_b19_l128_h32_8_d128", 19, 128, 32, 8, 128),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    batch_size = workload.batch_size
    append_len = workload.append_len
    num_qo_heads = workload.num_qo_heads
    num_kv_heads = workload.num_kv_heads
    head_dim = workload.head_dim
    rotary_dim = int(head_dim * workload.partial_rotary_factor)
    nnz = batch_size * append_len

    # q/k are slices of one packed qkv buffer, as in tests/test_rope.py, so they
    # carry the non-trivial row stride the kernel's stride arguments handle.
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

    # pos_ids: arange over the appended positions, repeated for every sequence.
    pos_ids = torch.cat(
        [
            torch.arange(append_len, dtype=torch.int32, device=device)
            for _ in range(batch_size)
        ]
    )

    return {
        "q": q,
        "k": k,
        "pos_ids": pos_ids,
        "rotary_dim": rotary_dim,
        "interleave": True,
        "rope_scale": 8.0,
        "rope_theta": 5e5,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "old_context_length": 8192.0,
    }
