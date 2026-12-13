# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

from dataclasses import dataclass, field

import torch


@dataclass
class Workload:
    name: str
    # Per-request number of draft tokens, as in
    # SpecDecodeMetadata.num_draft_tokens.
    num_draft_tokens: list[int] = field(default_factory=list)
    vocab_size: int = 1000
    is_ngram: bool = False


# Uniform-k shapes follow tests/v1/sample/test_rejection_sampler.py
# (vocab_size=1000, batch_size in {1, 4, 8}, k in {1, 3, 5}) and the PR's
# performance benchmark (Llama 3.1 8B => vocab_size=128256,
# --num_speculative_tokens 3). The mixed-length shapes follow the ragged
# spec_tokens the rejection sampler tests exercise ([[1, 2], [3]] and the
# empty-proposal case [[]]), which the flat/cu_num_draft_tokens interface is
# built for.
FULL_WORKLOADS = [
    Workload("bs1_k1_v1000_draft", num_draft_tokens=[1], vocab_size=1000,
             is_ngram=False),
    Workload("bs4_k3_v1000_draft", num_draft_tokens=[3] * 4, vocab_size=1000,
             is_ngram=False),
    Workload("bs8_k5_v1000_draft", num_draft_tokens=[5] * 8, vocab_size=1000,
             is_ngram=False),
    Workload("bs8_k5_v1000_ngram", num_draft_tokens=[5] * 8, vocab_size=1000,
             is_ngram=True),
    # Ragged: mixed per-request lengths including an empty proposal.
    Workload("bs4_mixed_v1000_draft", num_draft_tokens=[2, 1, 0, 3],
             vocab_size=1000, is_ngram=False),
    Workload("bs4_mixed_v1000_ngram", num_draft_tokens=[2, 1, 0, 3],
             vocab_size=1000, is_ngram=True),
    Workload("bs8_k3_v128256_draft", num_draft_tokens=[3] * 8,
             vocab_size=128256, is_ngram=False),
    Workload("bs8_k3_v128256_ngram", num_draft_tokens=[3] * 8,
             vocab_size=128256, is_ngram=True),
    Workload("bs8_mixed_v128256_ngram", num_draft_tokens=[3, 1, 0, 3, 2, 3,
                                                          1, 3],
             vocab_size=128256, is_ngram=True),
]

QUICK_WORKLOADS = [
    Workload("bs4_k3_v1000_draft", num_draft_tokens=[3] * 4, vocab_size=1000,
             is_ngram=False),
    Workload("bs4_mixed_v1000_ngram", num_draft_tokens=[2, 1, 0, 3],
             vocab_size=1000, is_ngram=True),
]

INVALID_TOKEN_ID = -1


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    num_draft_tokens = list(workload.num_draft_tokens)
    batch_size = len(num_draft_tokens)
    vocab_size = workload.vocab_size
    num_tokens = sum(num_draft_tokens)
    max_spec_len = max(num_draft_tokens)

    # Flat [num_tokens, vocab_size] layout (post-PR interface). Same
    # construction as the PR's test: uniform noise turned into proper
    # probability distributions with softmax.
    draft_probs = torch.softmax(
        torch.rand(num_tokens, vocab_size, dtype=torch.float32,
                   device=device),
        dim=-1,
    )
    target_probs = torch.softmax(
        torch.rand(num_tokens, vocab_size, dtype=torch.float32,
                   device=device),
        dim=-1,
    )
    draft_token_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(num_tokens, ),
        dtype=torch.int32,
        device=device,
    )
    cu_num_draft_tokens = torch.tensor(
        [sum(num_draft_tokens[:i + 1]) for i in range(batch_size)],
        dtype=torch.int32,
        device=device,
    )

    # Padded [batch_size, max_spec_len (+1), vocab_size] layout (pre-PR
    # interface). Built here, outside the timed region, so that neither
    # implementation pays for the layout conversion.
    position = torch.arange(max_spec_len, device=device)
    lens = torch.tensor(num_draft_tokens, dtype=torch.int64, device=device)
    start_idx = cu_num_draft_tokens.to(torch.int64) - lens
    valid_mask = position.unsqueeze(0) < lens.unsqueeze(1)
    flat_index = start_idx.unsqueeze(1) + position.unsqueeze(0)
    safe_index = torch.where(valid_mask, flat_index,
                             torch.zeros_like(flat_index))

    draft_token_ids_2d = torch.full((batch_size, max_spec_len),
                                    INVALID_TOKEN_ID,
                                    dtype=torch.int64,
                                    device=device)
    draft_token_ids_2d[valid_mask] = draft_token_ids.to(
        torch.int64)[safe_index[valid_mask]]

    # The pre-PR target_probs was padded to max_spec_len + 1 to include the
    # bonus-token row; only the first max_spec_len rows are used here.
    target_probs_3d = torch.zeros(batch_size,
                                  max_spec_len + 1,
                                  vocab_size,
                                  dtype=torch.float32,
                                  device=device)
    target_probs_3d[:, :max_spec_len, :][valid_mask] = target_probs[
        safe_index[valid_mask]]

    if workload.is_ngram:
        draft_probs_3d = None
        draft_probs_flat = None
    else:
        draft_probs_3d = torch.zeros(batch_size,
                                     max_spec_len,
                                     vocab_size,
                                     dtype=torch.float32,
                                     device=device)
        draft_probs_3d[valid_mask] = draft_probs[safe_index[valid_mask]]
        draft_probs_flat = draft_probs

    # One exponential distribution per request (Gumbel/exponential sampling
    # trick). Supplied as an input so that both implementations consume the
    # exact same randomness.
    q = torch.empty((batch_size, vocab_size), dtype=torch.float32,
                    device=device)
    q.exponential_()

    return {
        "draft_token_ids_2d": draft_token_ids_2d,
        "draft_probs_3d": draft_probs_3d,
        "target_probs_3d": target_probs_3d,
        "valid_mask": valid_mask,
        "flat_index": flat_index,
        "draft_token_ids": draft_token_ids,
        "draft_probs": draft_probs_flat,
        "target_probs": target_probs,
        "cu_num_draft_tokens": cu_num_draft_tokens,
        "num_draft_tokens": num_draft_tokens,
        "max_spec_len": max_spec_len,
        "q": q,
    }
