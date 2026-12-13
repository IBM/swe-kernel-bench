# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

# SPDX-License-Identifier: Apache-2.0
"""Workloads for the fused dequant-gather embedding kernel.

Shapes/dtypes/value ranges follow the PR's own test parametrization in
tests/kernels/quantization/test_quantized_embedding.py:
  num_bits in {2, 4, 8}, group_size in {0 (channel), 256},
  dtype in {float32, bfloat16}, num_ids in {1, 17, 4096},
  vocab = 1000, hidden = 2048.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_ids: int
    num_bits: int
    group_size: int  # 0 -> per-channel scales
    dtype: torch.dtype
    vocab: int = 1000
    hidden: int = 2048


FULL_WORKLOADS = [
    # channel-scale path (GROUP_SIZE == 0), all bit widths
    Workload("ids4096_b4_channel_bf16", num_ids=4096, num_bits=4, group_size=0,
             dtype=torch.bfloat16),
    Workload("ids4096_b8_channel_bf16", num_ids=4096, num_bits=8, group_size=0,
             dtype=torch.bfloat16),
    Workload("ids4096_b2_channel_bf16", num_ids=4096, num_bits=2, group_size=0,
             dtype=torch.bfloat16),
    Workload("ids4096_b4_channel_fp32", num_ids=4096, num_bits=4, group_size=0,
             dtype=torch.float32),
    # group-scale path (group_size = 256)
    Workload("ids4096_b4_group256_bf16", num_ids=4096, num_bits=4, group_size=256,
             dtype=torch.bfloat16),
    Workload("ids4096_b8_group256_bf16", num_ids=4096, num_bits=8, group_size=256,
             dtype=torch.bfloat16),
    Workload("ids4096_b2_group256_fp32", num_ids=4096, num_bits=2, group_size=256,
             dtype=torch.float32),
    # small / decode-sized batches
    Workload("ids17_b4_channel_bf16", num_ids=17, num_bits=4, group_size=0,
             dtype=torch.bfloat16),
    Workload("ids17_b4_group256_bf16", num_ids=17, num_bits=4, group_size=256,
             dtype=torch.bfloat16),
    Workload("ids1_b4_channel_bf16", num_ids=1, num_bits=4, group_size=0,
             dtype=torch.bfloat16),
]

QUICK_WORKLOADS = [
    Workload("ids4096_b4_channel_bf16", num_ids=4096, num_bits=4, group_size=0,
             dtype=torch.bfloat16),
    Workload("ids4096_b4_group256_bf16", num_ids=4096, num_bits=4, group_size=256,
             dtype=torch.bfloat16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    vocab, hidden = workload.vocab, workload.hidden
    num_bits = workload.num_bits
    pack_factor = 32 // num_bits

    # Random full-range int32 packed weights (covers the sign bit -> exercises the
    # arithmetic-shift + mask unpack path).
    weight_packed = torch.randint(
        -(2**31),
        2**31,
        (vocab, hidden // pack_factor),
        dtype=torch.int32,
        device=device,
    )

    num_groups = 1 if workload.group_size == 0 else hidden // workload.group_size
    weight_scale = (
        torch.rand(vocab, num_groups, dtype=workload.dtype, device=device) + 0.01
    )

    ids = torch.randint(
        0, vocab, (workload.num_ids,), dtype=torch.long, device=device
    )

    return {
        "ids": ids,
        "weight_packed": weight_packed,
        "weight_scale": weight_scale,
        "hidden": hidden,
        "num_bits": num_bits,
    }
