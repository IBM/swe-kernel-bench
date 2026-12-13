# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the Gumbel-sampling kernel.

Shapes and input construction follow the benchmark script in the PR description:
batch sizes [1, 1024], vocab size 200_000, FP32 logits, ``idx_mapping``/``temperature``/
``seed`` drawn per request and ``pos`` a small integer position per request.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch_size: int
    vocab_size: int
    # The PR's benchmark zeroes `temperature`, which makes the kernel take the greedy
    # path. `greedy` selects that; otherwise temperatures are drawn in (0, 1] so the
    # Gumbel-noise branch runs.
    greedy: bool = False
    apply_temperature: bool = False


FULL_WORKLOADS = [
    # The PR's own benchmark configurations (temperature.zero_(), apply_temperature=False).
    Workload("b1_v200k_greedy", batch_size=1, vocab_size=200 * 1000, greedy=True),
    Workload("b1024_v200k_greedy", batch_size=1024, vocab_size=200 * 1000, greedy=True),
    # Same shapes with non-zero temperature, which exercises the Gumbel-noise branch.
    Workload("b1_v200k_gumbel", batch_size=1, vocab_size=200 * 1000),
    Workload("b1024_v200k_gumbel", batch_size=1024, vocab_size=200 * 1000),
    Workload(
        "b1024_v200k_gumbel_temp",
        batch_size=1024,
        vocab_size=200 * 1000,
        apply_temperature=True,
    ),
]

QUICK_WORKLOADS = [
    Workload("b1024_v200k_greedy", batch_size=1024, vocab_size=200 * 1000, greedy=True),
    Workload("b1024_v200k_gumbel", batch_size=1024, vocab_size=200 * 1000),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    batch_size = workload.batch_size
    vocab_size = workload.vocab_size

    logits = torch.randn(batch_size, vocab_size, dtype=torch.float32, device=device)
    idx_mapping = torch.randint(
        0, batch_size, (batch_size,), dtype=torch.int32, device=device
    )
    temperature = torch.rand(batch_size, dtype=torch.float32, device=device)
    if workload.greedy:
        temperature.zero_()
    else:
        # Keep temperatures strictly positive so the Gumbel branch is taken.
        temperature.clamp_(min=0.1)
    seed = torch.randint(0, 1000000, (batch_size,), dtype=torch.int64, device=device)
    pos = torch.randint(0, 100, (batch_size,), dtype=torch.int64, device=device)

    return {
        "logits": logits,
        "idx_mapping": idx_mapping,
        "temperature": temperature,
        "seed": seed,
        "pos": pos,
        "apply_temperature": workload.apply_temperature,
    }
