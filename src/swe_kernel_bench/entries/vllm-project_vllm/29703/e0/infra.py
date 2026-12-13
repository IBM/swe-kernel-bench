# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_reqs: int
    vocab_size: int
    # Number of prompt / output tokens per request (the padded token-id tensors are
    # rectangular, so these are per-request lengths before padding).
    num_prompt_tokens: int
    num_output_tokens: int
    repetition_penalty: float
    frequency_penalty: float
    presence_penalty: float


# vocab sizes: 1019/151936 (Qwen)/202048 (llama 4) and batch sizes 1/2/32/256/1024 are the
# parametrizations of tests/kernels/test_apply_repetition_penalties.py; the per-request token
# counts follow that test's `vocab_size // 200` repeated-token construction. The small
# 1024-vocab / 64-prompt / 20-output shapes come from tests/v1/sample/test_sampler.py
# (VOCAB_SIZE, MAX_NUM_PROMPT_TOKENS, NUM_OUTPUT_TOKENS). Penalty values: 1.05 repetition
# from the kernel test, +/-2.0 frequency/presence from the sampler tests.
FULL_WORKLOADS = [
    Workload(
        "reqs32_vocab1024_all",
        num_reqs=32,
        vocab_size=1024,
        num_prompt_tokens=64,
        num_output_tokens=20,
        repetition_penalty=1.05,
        frequency_penalty=2.0,
        presence_penalty=2.0,
    ),
    Workload(
        "reqs256_vocab1019_all",
        num_reqs=256,
        vocab_size=1019,
        num_prompt_tokens=64,
        num_output_tokens=20,
        repetition_penalty=1.05,
        frequency_penalty=2.0,
        presence_penalty=-2.0,
    ),
    Workload(
        "reqs1_vocab151936_all",
        num_reqs=1,
        vocab_size=151936,
        num_prompt_tokens=759,
        num_output_tokens=759,
        repetition_penalty=1.05,
        frequency_penalty=2.0,
        presence_penalty=2.0,
    ),
    Workload(
        "reqs32_vocab151936_all",
        num_reqs=32,
        vocab_size=151936,
        num_prompt_tokens=759,
        num_output_tokens=759,
        repetition_penalty=1.05,
        frequency_penalty=2.0,
        presence_penalty=2.0,
    ),
    Workload(
        "reqs32_vocab151936_rep_only",
        num_reqs=32,
        vocab_size=151936,
        num_prompt_tokens=759,
        num_output_tokens=759,
        repetition_penalty=1.05,
        frequency_penalty=0.0,
        presence_penalty=0.0,
    ),
    Workload(
        "reqs256_vocab151936_all",
        num_reqs=256,
        vocab_size=151936,
        num_prompt_tokens=759,
        num_output_tokens=759,
        repetition_penalty=1.05,
        frequency_penalty=2.0,
        presence_penalty=2.0,
    ),
    Workload(
        "reqs256_vocab202048_all",
        num_reqs=256,
        vocab_size=202048,
        num_prompt_tokens=1010,
        num_output_tokens=1010,
        repetition_penalty=1.05,
        frequency_penalty=2.0,
        presence_penalty=2.0,
    ),
    Workload(
        "reqs1024_vocab202048_all",
        num_reqs=1024,
        vocab_size=202048,
        num_prompt_tokens=1010,
        num_output_tokens=1010,
        repetition_penalty=1.05,
        frequency_penalty=2.0,
        presence_penalty=2.0,
    ),
]

QUICK_WORKLOADS = [
    Workload(
        "reqs32_vocab1024_all",
        num_reqs=32,
        vocab_size=1024,
        num_prompt_tokens=64,
        num_output_tokens=20,
        repetition_penalty=1.05,
        frequency_penalty=2.0,
        presence_penalty=2.0,
    ),
    Workload(
        "reqs32_vocab151936_all",
        num_reqs=32,
        vocab_size=151936,
        num_prompt_tokens=759,
        num_output_tokens=759,
        repetition_penalty=1.05,
        frequency_penalty=2.0,
        presence_penalty=2.0,
    ),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    num_reqs = workload.num_reqs
    vocab_size = workload.vocab_size

    logits = torch.randn(num_reqs, vocab_size, dtype=torch.float32, device=device)

    # Token ids of the tokens already seen by each request. Drawn uniformly from the
    # vocabulary, as in tests/kernels/test_apply_repetition_penalties.py.
    prompt_token_ids = torch.randint(
        0,
        vocab_size,
        (num_reqs, workload.num_prompt_tokens),
        dtype=torch.int64,
        device=device,
    )
    output_token_ids = torch.randint(
        0,
        vocab_size,
        (num_reqs, workload.num_output_tokens),
        dtype=torch.int64,
        device=device,
    )

    # The persistent per-request-state bin count tensors, maintained across steps and
    # indexed by request-state slot rather than by batch position. The batch occupies a
    # shuffled subset of the slots, so `idx_mapping` is a real gather.
    num_req_states = 2 * num_reqs
    idx_mapping = torch.randperm(num_req_states, device=device)[:num_reqs].to(
        torch.int32
    )

    prompt_bin_counts = torch.zeros(
        num_req_states, vocab_size, dtype=torch.int32, device=device
    )
    output_bin_counts = torch.zeros(
        num_req_states, vocab_size, dtype=torch.int32, device=device
    )
    idx = idx_mapping.to(torch.int64)
    prompt_bin_counts[idx] = (
        torch.zeros(num_reqs, vocab_size, dtype=torch.int32, device=device).scatter_add_(
            1, prompt_token_ids, torch.ones_like(prompt_token_ids, dtype=torch.int32)
        )
    )
    output_bin_counts[idx] = (
        torch.zeros(num_reqs, vocab_size, dtype=torch.int32, device=device).scatter_add_(
            1, output_token_ids, torch.ones_like(output_token_ids, dtype=torch.int32)
        )
    )

    repetition_penalty = torch.full(
        (num_reqs,),
        workload.repetition_penalty,
        dtype=torch.float32,
        device=device,
    )
    frequency_penalty = torch.full(
        (num_reqs,), workload.frequency_penalty, dtype=torch.float32, device=device
    )
    presence_penalty = torch.full(
        (num_reqs,), workload.presence_penalty, dtype=torch.float32, device=device
    )

    return {
        "logits": logits,
        "prompt_token_ids": prompt_token_ids,
        "output_token_ids": output_token_ids,
        "idx_mapping": idx_mapping,
        "prompt_bin_counts": prompt_bin_counts,
        "output_bin_counts": output_bin_counts,
        "repetition_penalty": repetition_penalty,
        "frequency_penalty": frequency_penalty,
        "presence_penalty": presence_penalty,
    }
