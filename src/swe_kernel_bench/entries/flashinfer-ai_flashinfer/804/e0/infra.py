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

"""Workloads for the DeepSeek MLA paged attention decode kernel.

Shapes and tensor construction follow ``benchmarks/bench_deepseek_mla.py``
(``bench_deepseek_mla_decode``) and ``tests/test_deepseek_mla.py``
(``test_batch_mla_page_attention``) from the flashinfer repository.
"""

from dataclasses import dataclass

import torch

# MLA after matrix absorption: head_dim_qk = 576 (ckv 512 + kpe 64), head_dim_vo = 512.
HEAD_DIM_CKV = 512
HEAD_DIM_KPE = 64


@dataclass
class Workload:
    name: str
    batch_size: int
    seq_len: int
    num_heads: int
    page_size: int = 1


# batch_size / seq_len / num_heads grid from the PR's benchmark table
# (bench_deepseek_mla.py __main__: 768 x {1024, 2048} x {16, 32, 64}).
#
# Only these six configurations are benchmarked. The baseline decode path selects
# between the plain and the split-KV (partitioned + merge-states) kernel by
# occupancy: it keeps the plain kernel exactly when batch_size * gdy >=
# max_grid_size, where gdy = ceil_div(num_heads, 16). With batch_size=768 the
# baseline grid is 768..3072 CTAs for num_heads 16..64, which saturates any
# current GPU's max_grid_size, so the real pre-PR planner takes the
# non-partitioned branch -- the one lifted into source.py -- for every workload
# here. Smaller test-derived shapes (e.g. batch_size=37) fall under that
# threshold and would have the real wrapper partition the KV range instead, so
# benchmarking them against the non-partitioned baseline would compare against a
# path the pre-PR code would not have chosen; they are deliberately excluded.
FULL_WORKLOADS = [
    Workload("bs768_kv1024_h16", batch_size=768, seq_len=1024, num_heads=16),
    Workload("bs768_kv1024_h32", batch_size=768, seq_len=1024, num_heads=32),
    Workload("bs768_kv1024_h64", batch_size=768, seq_len=1024, num_heads=64),
    Workload("bs768_kv2048_h16", batch_size=768, seq_len=2048, num_heads=16),
    Workload("bs768_kv2048_h32", batch_size=768, seq_len=2048, num_heads=32),
    Workload("bs768_kv2048_h64", batch_size=768, seq_len=2048, num_heads=64),
]

QUICK_WORKLOADS = [
    Workload("bs768_kv1024_h16", batch_size=768, seq_len=1024, num_heads=16),
    Workload("bs768_kv2048_h32", batch_size=768, seq_len=2048, num_heads=32),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    batch_size = workload.batch_size
    seq_len = workload.seq_len
    num_heads = workload.num_heads
    page_size = workload.page_size

    # Decode: one query token per request (qo_len == 1), as in bench_deepseek_mla_decode.
    q_nope = torch.randn(
        batch_size * 1, num_heads, HEAD_DIM_CKV, dtype=torch.half, device=device
    )
    q_pe = torch.randn(
        batch_size * 1, num_heads, HEAD_DIM_KPE, dtype=torch.half, device=device
    )
    ckv = torch.randn(
        batch_size * seq_len // page_size,
        page_size,
        HEAD_DIM_CKV,
        dtype=torch.half,
        device=device,
    )
    kpe = torch.randn(
        batch_size * seq_len // page_size,
        page_size,
        HEAD_DIM_KPE,
        dtype=torch.half,
        device=device,
    )

    # sm_scale over the concatenated qk head dim, as in the benchmark and test.
    sm_scale = 1.0 / ((HEAD_DIM_CKV + HEAD_DIM_KPE) ** 0.5)

    kv_indptr = (
        torch.arange(0, batch_size + 1, device=device).int() * seq_len // page_size
    )
    kv_indices = torch.arange(
        0, batch_size * seq_len // page_size, device=device
    ).int()
    kv_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)

    return {
        "q_nope": q_nope,
        "q_pe": q_pe,
        "ckv": ckv,
        "kpe": kpe,
        "kv_indptr": kv_indptr,
        "kv_indices": kv_indices,
        "kv_lens": kv_lens,
        "page_size": page_size,
        "sm_scale": sm_scale,
    }
