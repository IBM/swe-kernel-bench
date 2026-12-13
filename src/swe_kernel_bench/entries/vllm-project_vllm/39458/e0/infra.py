# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the DeepSeek-V3.2 indexer uniform-decode metadata expansion.

The extracted region is the uniform-decode-length branch of
``DeepseekV32IndexerMetadataBuilder._prepare_decode_tensors``. Its shape
parameters are: the number of decode requests in one metadata build
(``num_decodes``), the uniform per-request decode length
(``max_decode_len == next_n == 1 + num_speculative_tokens``), the block-table
row width, and the per-request total sequence lengths.

Grounding of each parameter:

* ``num_decodes`` / ``max_decode_len`` / ``seq_lens`` come from the uniform
  query-length spec-decode batch specs in vLLM's own MLA attention-backend
  tests (``tests/v1/attention/test_mla_backends.py::BATCH_SPECS``, which
  ``tests/v1/attention/test_sparse_mla_backends.py`` imports for the sparse
  MLA backends):

    "spec_decode_small":  seq_lens=[128, 256, 512, 1024],              query_lens=[4]*4
    "spec_decode_medium": seq_lens=[512, 1024, 2048, 512, 1024, 2048], query_lens=[8]*6
    "large_decode":       seq_lens=[2048]*32,                          query_lens=[1]*32

  ``query_lens`` is the decode length, so these give
  (num_decodes=4, max_decode_len=4) and (num_decodes=6, max_decode_len=8) with
  the listed sequence lengths. Both have uniform query lengths, i.e.
  ``min_decode_len == max_decode_len``, which is exactly the branch the PR
  adds; both also satisfy ``max_decode_len > 2`` so the flattening path is
  reached at all (``natively_supported_next_n = [1, 2]``). ``large_decode``
  supplies the request-count stress point; it is combined with the PR's own
  MTP=3 speculative window (``max_decode_len = next_n = 4``) rather than its
  own ``query_lens=[1]*32``, since decode length 1 does not reach this branch.
* ``max_decode_len = 4`` is additionally the PR's own benchmark configuration
  (DeepSeek-V3.2-NVFP4, TP=8, B300, MTP=3 => ``next_n = 4``).
* ``max_num_blocks_per_req`` (block-table row width) is computed the way the
  test helper ``create_common_attn_metadata`` computes it:
  ``cdiv(max(seq_lens), block_size)`` with ``block_size = 64``
  (``DeepseekV32IndexerBackend.get_supported_kernel_block_sizes`` returns
  ``[64]`` on CUDA). The production buffer is instead sized
  ``cdiv(max_model_len, block_size * cp_world_size)``; DeepSeek-V3.2's
  ``max_model_len = 163840`` therefore bounds that width at 2560 columns, and
  the ``wide_block_table`` workload uses that bound to cover the widest row
  copy the kernel can be asked to perform.
* Block ids are drawn like the test helper's non-``arange`` path: random ids
  into a KV cache of ``batch_size * max_blocks`` blocks.
* The persistent buffers are pre-allocated in the builder ``__init__`` (sized
  by ``max_num_batched_tokens`` / ``max_num_seqs``), so they are inputs here
  rather than part of the timed work.
"""

from dataclasses import dataclass, field

import torch

BLOCK_SIZE = 64  # DeepseekV32IndexerBackend.get_supported_kernel_block_sizes() -> [64]


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


@dataclass
class Workload:
    name: str
    max_decode_len: int  # next_n = 1 + num_speculative_tokens (uniform decode length)
    seq_lens: list[int] = field(default_factory=list)  # per-request total seq length
    # Block-table row width. None -> cdiv(max(seq_lens), BLOCK_SIZE), matching
    # tests/v1/attention/utils.py::create_common_attn_metadata.
    max_num_blocks_per_req: int | None = None
    max_num_seqs: int = 256  # scheduler_config.max_num_seqs (arange_buffer sizing)

    @property
    def num_decodes(self) -> int:
        return len(self.seq_lens)


# BATCH_SPECS entries with uniform query_lens (min_decode_len == max_decode_len)
# and query_len > 2, plus the large_decode request count at the PR's MTP=3 window.
_SPEC_DECODE_SMALL = [128, 256, 512, 1024]
_SPEC_DECODE_MEDIUM = [512, 1024, 2048, 512, 1024, 2048]
_LARGE_DECODE = [2048] * 32

FULL_WORKLOADS = [
    # BATCH_SPECS["spec_decode_small"]: 4 reqs, query_lens=[4]*4.
    Workload("spec_decode_small", max_decode_len=4, seq_lens=_SPEC_DECODE_SMALL),
    # BATCH_SPECS["spec_decode_medium"]: 6 reqs, query_lens=[8]*6.
    Workload("spec_decode_medium", max_decode_len=8, seq_lens=_SPEC_DECODE_MEDIUM),
    # BATCH_SPECS["large_decode"] request count (32 reqs @ 2048) at the PR's
    # MTP=3 speculative window (next_n = max_decode_len = 4).
    Workload("large_decode_mtp3", max_decode_len=4, seq_lens=_LARGE_DECODE),
    # Widest block-table row the production buffer allows: DeepSeek-V3.2
    # max_model_len=163840 with block_size=64 -> cdiv(163840, 64) = 2560 columns.
    Workload(
        "wide_block_table_mtp3",
        max_decode_len=4,
        seq_lens=_LARGE_DECODE,
        max_num_blocks_per_req=_cdiv(163840, BLOCK_SIZE),
    ),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[0],
    FULL_WORKLOADS[1],
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    num_decodes = workload.num_decodes
    max_decode_len = workload.max_decode_len
    num_decode_tokens = num_decodes * max_decode_len

    # Uniform decode lengths: every request validates max_decode_len tokens.
    decode_lens_cpu = torch.full(
        (num_decodes,), max_decode_len, dtype=torch.int32
    )
    decode_lens = decode_lens_cpu.to(device)

    # query_start_loc for the decode prefix: cumulative sum of decode_lens.
    query_start_loc = torch.arange(
        0, num_decode_tokens, max_decode_len, dtype=torch.int32, device=device
    )

    # Per-request total sequence lengths (context + the decode tokens), taken
    # from the batch spec.
    seq_lens = torch.tensor(workload.seq_lens, dtype=torch.int32, device=device)

    # Block table: max_blocks = cdiv(max(seq_lens), block_size), random block
    # ids into a cache of batch_size * max_blocks blocks.
    max_blocks = workload.max_num_blocks_per_req
    if max_blocks is None:
        max_blocks = _cdiv(max(workload.seq_lens), BLOCK_SIZE)
    num_kv_blocks = num_decodes * max_blocks
    block_table = torch.randint(
        0,
        num_kv_blocks,
        (num_decodes, max_blocks),
        dtype=torch.int32,
        device=device,
    )

    # Persistent buffers allocated once in the metadata builder's __init__.
    # Two independent buffer sets are provided (``*_a`` for the eager path,
    # ``*_b`` for the fused path) because each implementation writes its results
    # in place into its own builder's buffers and returns views into them; a
    # single shared set would make the two returned views alias the same storage.
    # Both sets are identically shaped and pre-allocated outside the timed call,
    # so neither implementation does allocation or copy work the other doesn't.
    max_num_batched_tokens = max(2048, num_decode_tokens)

    def _buffers():
        return (
            torch.zeros((max_num_batched_tokens,), dtype=torch.int32, device=device),
            torch.zeros((max_num_batched_tokens,), dtype=torch.int32, device=device),
            torch.zeros(
                (max_num_batched_tokens, max_blocks),
                dtype=torch.int32,
                device=device,
            ),
        )

    seq_buf_a, lens_buf_a, bt_buf_a = _buffers()
    seq_buf_b, lens_buf_b, bt_buf_b = _buffers()

    arange_buffer = torch.arange(
        workload.max_num_seqs * max_decode_len, dtype=torch.int32, device=device
    )

    return {
        "seq_lens": seq_lens,
        "block_table": block_table,
        "decode_lens": decode_lens,
        "decode_lens_cpu": decode_lens_cpu,
        "query_start_loc": query_start_loc,
        "decode_seq_lens_buffer_a": seq_buf_a,
        "expanded_block_table_buffer_a": bt_buf_a,
        "decode_lens_buffer_a": lens_buf_a,
        "decode_seq_lens_buffer_b": seq_buf_b,
        "expanded_block_table_buffer_b": bt_buf_b,
        "decode_lens_buffer_b": lens_buf_b,
        "arange_buffer": arange_buffer,
        "num_decodes": num_decodes,
        "num_decode_tokens": num_decode_tokens,
        "max_decode_len": max_decode_len,
    }
