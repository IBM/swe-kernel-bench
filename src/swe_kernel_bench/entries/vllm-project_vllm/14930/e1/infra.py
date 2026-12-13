# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for greedy rejection sampling in speculative decoding."""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch


@dataclass
class Workload:
    name: str
    # Per-request number of draft (speculative) tokens. Explicit lists give the
    # variable-length batches the flattened layout is designed for.
    num_draft_tokens: list[int] = field(default_factory=list)
    vocab_size: int = 128256
    # Position (within each request) of the first draft token whose id differs
    # from the target model's greedy token id. None => every draft token of
    # every request is accepted, so the bonus token is appended.
    #   0        -> first token rejected (nothing accepted)
    #   "middle" -> rejection halfway through the request
    #   "last"   -> only the final draft token rejected
    mismatch: Optional[object] = None


def _uniform(batch_size: int, k: int) -> list[int]:
    return [k] * batch_size


# Every workload below traces to the PR:
#
#  * k=3 with vocab_size=128256: the PR's end-to-end throughput benchmark ran
#    ngram spec decode on Llama 3.1 8B (vocab 128256) with
#    `--num_speculative_tokens 3`. Batch size 256 is the batch the serving
#    benchmark's scheduler runs up to (max_num_seqs, documented as "in the
#    common case, max_num_seqs is 256" in vllm/config.py); batch size 1 is the
#    single-request end of the same sweep and the batch of the PR's greedy
#    tests. The four acceptance depths (all accepted / first rejected /
#    rejected halfway / only the last rejected) are the greedy-test acceptance
#    patterns applied at the benchmark's k.
#  * The vocab_size=100 cases are the PR's own greedy unit tests, whose
#    `create_logits_tensor` default vocabulary is 100:
#      test_perfect_match / test_early_mismatch  -> spec_tokens [[1, 2, 3]]
#      test_multiple_sequences                   -> [[1, 2], [3]]
#      test_single_token_sequence                -> [[1]]
#      test_empty_sequence                       -> [[]]
#      test_multiple_mismatches                  -> [[1, 2, 3], [4, 5, 6]]
#      test_parametrized_cases (mixed matches)   -> [[1, 2], [3, 4]]
#  * `num_draft_tokens=[3, 0, 2, 0, 1]` is the worked example the model runner's
#    `_calc_spec_decode_metadata` is documented with.
FULL_WORKLOADS = [
    # ngram proposer, num_speculative_tokens=3, Llama 3.1 8B vocabulary.
    Workload("bs1_k3_perfect", num_draft_tokens=_uniform(1, 3)),
    Workload("bs256_k3_perfect", num_draft_tokens=_uniform(256, 3)),
    Workload("bs256_k3_first_mismatch",
             num_draft_tokens=_uniform(256, 3),
             mismatch=0),
    Workload("bs256_k3_mid_mismatch",
             num_draft_tokens=_uniform(256, 3),
             mismatch="middle"),
    Workload("bs256_k3_last_mismatch",
             num_draft_tokens=_uniform(256, 3),
             mismatch="last"),
    # Greedy unit-test cases (vocab_size=100).
    Workload("test_perfect_match",
             num_draft_tokens=[3],
             vocab_size=100),
    Workload("test_early_mismatch",
             num_draft_tokens=[3],
             vocab_size=100,
             mismatch="middle"),
    Workload("test_multiple_sequences",
             num_draft_tokens=[2, 1],
             vocab_size=100),
    Workload("test_single_token_sequence",
             num_draft_tokens=[1],
             vocab_size=100),
    Workload("test_empty_sequence", num_draft_tokens=[0], vocab_size=100),
    Workload("test_multiple_mismatches",
             num_draft_tokens=[3, 3],
             vocab_size=100,
             mismatch="middle"),
    Workload("test_mixed_matches",
             num_draft_tokens=[2, 2],
             vocab_size=100,
             mismatch="last"),
    # The model runner's documented variable-length example, including the
    # zero-draft-token requests.
    Workload("mixed_3_0_2_0_1",
             num_draft_tokens=[3, 0, 2, 0, 1],
             vocab_size=100),
    Workload("mixed_3_0_2_0_1_mid",
             num_draft_tokens=[3, 0, 2, 0, 1],
             vocab_size=100,
             mismatch="middle"),
]

QUICK_WORKLOADS = [
    Workload("bs1_k3_perfect", num_draft_tokens=_uniform(1, 3)),
    Workload("mixed_3_0_2_0_1",
             num_draft_tokens=[3, 0, 2, 0, 1],
             vocab_size=100),
    Workload("test_multiple_mismatches",
             num_draft_tokens=[3, 3],
             vocab_size=100,
             mismatch="middle"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    num_draft_tokens = list(workload.num_draft_tokens)
    batch_size = len(num_draft_tokens)
    vocab_size = workload.vocab_size
    num_tokens = sum(num_draft_tokens)
    max_spec_len = max(num_draft_tokens)

    cu_num_draft_tokens_np = np.cumsum(num_draft_tokens, dtype=np.int32)
    cu_num_draft_tokens = torch.from_numpy(cu_num_draft_tokens_np).to(device)

    # Flat draft token ids, laid out request by request.
    draft_token_ids = torch.randint(0,
                                    vocab_size, (num_tokens, ),
                                    dtype=torch.int32,
                                    device=device)

    # The target model's greedy token id for each draft position. It equals the
    # draft token id (accepted) except at the request-relative position given by
    # `workload.mismatch`, which is where the accept loop stops.
    target_argmax = draft_token_ids.clone()
    if workload.mismatch is not None:
        mismatch_rows = []
        for req_idx, n in enumerate(num_draft_tokens):
            if n == 0:
                continue
            if workload.mismatch == "middle":
                pos = n // 2
            elif workload.mismatch == "last":
                pos = n - 1
            else:
                pos = int(workload.mismatch)
                if pos >= n:
                    continue
            mismatch_rows.append(int(cu_num_draft_tokens_np[req_idx]) - n + pos)
        if mismatch_rows:
            idx = torch.tensor(mismatch_rows,
                               dtype=torch.long,
                               device=device)
            target_argmax[idx] = ((target_argmax[idx].to(torch.int64) + 1) %
                                  vocab_size).to(torch.int32)

    bonus_token_ids = torch.randint(0,
                                    vocab_size, (batch_size, ),
                                    dtype=torch.int32,
                                    device=device)

    # Build the target logits the way the PR's tests do: one clearly dominant
    # entry (100.0 against -100.0) per row, so that argmax over each row is a
    # known token id. The target model emits logits for every position it was
    # run on: for each request, its draft positions followed by its bonus
    # position. `flat_target_probs` holds all of them (the pre-PR layout), and
    # `target_probs` holds only the draft-position rows.
    # For each flat row: which draft position it holds (or which request's bonus
    # token, for the rows appended after every request's draft positions).
    # Assembled on the host so that a request with zero draft tokens (the
    # `[[]]` case of the PR's test_empty_sequence, and the 0-length requests of
    # the [3, 0, 2, 0, 1] example) contributes only its bonus row.
    target_argmax_cpu = target_argmax.tolist()
    bonus_token_ids_cpu = bonus_token_ids.tolist()
    flat_argmax_list = []
    running = 0
    for req_idx, n in enumerate(num_draft_tokens):
        for j in range(n):
            flat_argmax_list.append(target_argmax_cpu[running + j])
        flat_argmax_list.append(bonus_token_ids_cpu[req_idx])
        running += n

    flat_argmax = torch.tensor(flat_argmax_list,
                               dtype=torch.int64,
                               device=device)

    flat_target_probs = torch.full((num_tokens + batch_size, vocab_size),
                                   -100.0,
                                   dtype=torch.float32,
                                   device=device)
    flat_target_probs.scatter_(1, flat_argmax.unsqueeze(1), 100.0)

    target_probs = torch.full((num_tokens, vocab_size),
                              -100.0,
                              dtype=torch.float32,
                              device=device)
    if num_tokens > 0:
        target_probs.scatter_(1,
                              target_argmax.to(torch.int64).unsqueeze(1),
                              100.0)

    # The pre-PR sampler received the draft tokens as a list of per-request
    # python lists.
    draft_token_ids_cpu = draft_token_ids.cpu().tolist()
    draft_token_ids_list = []
    running = 0
    for n in num_draft_tokens:
        draft_token_ids_list.append(draft_token_ids_cpu[running:running + n])
        running += n

    return {
        "draft_token_ids_list": draft_token_ids_list,
        "draft_token_ids": draft_token_ids,
        "num_draft_tokens": num_draft_tokens,
        "max_spec_len": max_spec_len,
        "cu_num_draft_tokens": cu_num_draft_tokens,
        "target_probs": target_probs,
        "flat_target_probs": flat_target_probs,
        "bonus_token_ids": bonus_token_ids,
    }
