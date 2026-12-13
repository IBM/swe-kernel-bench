# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the gumbel sampling argmax-over-vocab reduction.

Shapes and input construction follow vLLM's own sampler tests and the dummy
sampling metadata the gpu model runner profiles with:
  * tests/v1/sample/test_topk_topp_sampler.py: BATCH_SIZE = 1024,
    VOCAB_SIZE = 128 * 1024, logits drawn with torch.rand, and a per-request
    boolean mask built with torch.randint(0, 2, (BATCH_SIZE,), dtype=bool).
  * tests/v1/sample/test_sampler.py: MAX_NUM_REQS = 256, VOCAB_SIZE = 1024.
  * vllm/v1/worker/gpu/states.py SamplingMetadata.make_dummy: seeds and pos are
    int64 tensors, and is_greedy comes from `temperature == 0`.
  * vllm/config/scheduler.py: DEFAULT_MAX_NUM_SEQS = 128.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_reqs: int
    vocab_size: int
    # Fraction of requests doing random (gumbel-noise) sampling; the rest are
    # greedy. The kernel branches per request on is_greedy.
    random_frac: float


FULL_WORKLOADS = [
    # tests/v1/sample/test_sampler.py sizes: small vocab, one tile per request.
    Workload("reqs256_vocab1k_mixed", num_reqs=256, vocab_size=1024, random_frac=0.5),
    # DEFAULT_MAX_NUM_SEQS with a realistic vocab.
    Workload("reqs128_vocab128k_mixed", num_reqs=128, vocab_size=128 * 1024, random_frac=0.5),
    Workload("reqs128_vocab128k_greedy", num_reqs=128, vocab_size=128 * 1024, random_frac=0.0),
    Workload("reqs128_vocab128k_random", num_reqs=128, vocab_size=128 * 1024, random_frac=1.0),
    # Few requests, large vocab: the case the PR targets, where one block per
    # request leaves the GPU idle.
    Workload("reqs8_vocab128k_mixed", num_reqs=8, vocab_size=128 * 1024, random_frac=0.5),
    Workload("reqs1_vocab128k_random", num_reqs=1, vocab_size=128 * 1024, random_frac=1.0),
    # tests/v1/sample/test_topk_topp_sampler.py sizes.
    Workload("reqs1024_vocab128k_mixed", num_reqs=1024, vocab_size=128 * 1024, random_frac=0.5),
]

QUICK_WORKLOADS = [
    Workload("reqs256_vocab1k_mixed", num_reqs=256, vocab_size=1024, random_frac=0.5),
    Workload("reqs128_vocab128k_mixed", num_reqs=128, vocab_size=128 * 1024, random_frac=0.5),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    num_reqs = workload.num_reqs
    vocab_size = workload.vocab_size

    # Logits reaching gumbel_sample are float32 (already divided by temperature
    # and passed through apply_top_k_top_p). Drawn like the sampler tests do.
    logits = torch.rand((num_reqs, vocab_size), dtype=torch.float32, device=device)

    # is_greedy is `temperature == 0`, i.e. a bool tensor, one entry per request.
    num_random = int(round(num_reqs * workload.random_frac))
    is_greedy = torch.ones(num_reqs, dtype=torch.bool, device=device)
    if num_random > 0:
        perm = torch.randperm(num_reqs, device=device)[:num_random]
        is_greedy[perm] = False

    # seeds and pos are int64 per-request tensors.
    seed = torch.randint(0, 2**31 - 1, (num_reqs,), dtype=torch.int64, device=device)
    pos = torch.randint(0, 4096, (num_reqs,), dtype=torch.int64, device=device)

    return {
        "logits": logits,
        "is_greedy": is_greedy,
        "seed": seed,
        "pos": pos,
    }
