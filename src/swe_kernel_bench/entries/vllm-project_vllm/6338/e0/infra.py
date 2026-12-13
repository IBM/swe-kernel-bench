# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the advance_step decode-input update.

Every shape/value range below traces to the PR:

  * ``bs32_block32`` is the PR's own test batch:
    tests/spec_decode/test_multi_step_worker.py
    (test_use_draft_model_runner_advance_step) uses batch_size=32,
    block_size=32 and num_gpu_blocks = 2048 // block_size = 64 *physical*
    blocks in total.  Its batch comes from tests/spec_decode/utils.py
    ``create_batch`` (prompt_len=10, prev_output_token_len=10, k=5), so each
    sequence's final length is 10 + 10 + 5 + 1 = 26 tokens, i.e. exactly one
    32-token block per sequence, and the per-sequence block IDs are popped
    from the single 64-block pool.  At the advance_step call the sequence has
    prompt + prior output + the draft tokens produced so far, so
    seq_len in [20, 25].
  * ``bs1_block16`` / ``bs33_pad40_block16`` come from the PR description's
    benchmark: ``benchmark_latency.py --model JackFram/llama-160m
    --speculative-model JackFram/llama-68m --input-len 256 --output-len 128
    --batch-size 1`` with the default block_size of 16.  Sequence length grows
    to 256 + 128 = 384 tokens, so 24 allocated blocks per sequence.  The block
    table handed to the kernel is the cuda-graph one, whose width is
    ``max_seq_len_to_capture // block_size`` (= 2048 // 16 = 128 for
    llama-68m) -- vllm/worker/model_runner.py ``get_max_block_per_batch`` /
    ``graph_block_tables``.
  * ``num_seqs > num_queries`` models the cuda-graph padded batch: captured
    batch sizes are 1, 2, 4 then every multiple of 8 up to 256
    (``_BATCH_SIZES_TO_CAPTURE`` / ``_get_graph_batch_size``), so 33 real
    queries run in a 40-row graph.  Rows in [num_queries, num_seqs) are
    padding and must be left untouched.
  * ``bs256_block16`` is the largest captured cuda-graph batch size.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_seqs: int
    num_queries: int
    block_size: int
    # Number of columns of the block table handed to the kernel.
    table_width: int
    # Blocks actually allocated to each sequence (<= table_width); the next
    # position always falls inside this prefix.
    blocks_per_seq: int
    # Size of the physical KV-block pool the block IDs are drawn from.
    num_gpu_blocks: int


# PR test batch: one 32-token block per sequence out of a 64-block pool.
_PR_TEST = dict(block_size=32, table_width=64, blocks_per_seq=1,
                num_gpu_blocks=64)
# PR benchmark: 384-token sequences, block_size 16 -> 24 blocks per sequence,
# cuda-graph table width 2048 // 16 = 128.
_PR_BENCH = dict(block_size=16, table_width=128, blocks_per_seq=24,
                 num_gpu_blocks=4096)

FULL_WORKLOADS = [
    Workload("bs1_block16", num_seqs=1, num_queries=1, **_PR_BENCH),
    Workload("bs32_block32", num_seqs=32, num_queries=32, **_PR_TEST),
    # 33 real queries padded up to the captured graph batch size of 40.
    Workload("bs33_pad40_block16", num_seqs=40, num_queries=33, **_PR_BENCH),
    Workload("bs256_block16", num_seqs=256, num_queries=256, **_PR_BENCH),
]

QUICK_WORKLOADS = [
    Workload("bs1_block16", num_seqs=1, num_queries=1, **_PR_BENCH),
    Workload("bs32_block32", num_seqs=32, num_queries=32, **_PR_TEST),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    num_seqs = workload.num_seqs
    num_queries = workload.num_queries
    block_size = workload.block_size
    table_width = workload.table_width
    blocks_per_seq = workload.blocks_per_seq
    num_gpu_blocks = workload.num_gpu_blocks

    vocab_size = 32000

    # Decode step: the next position (seq_len) must stay inside the blocks
    # allocated to the sequence, i.e. seq_len <= blocks_per_seq*block_size - 1.
    max_seq_len = blocks_per_seq * block_size - 1
    if blocks_per_seq == 1:
        # PR test batch: prompt 10 + prior output 10 + up to k=5 draft tokens.
        low_seq_len = 20
    else:
        # PR benchmark: at least the 256-token prompt is in the KV cache.
        low_seq_len = min(256, max_seq_len)
    seq_lens = torch.randint(low_seq_len,
                             max_seq_len + 1, (num_seqs, ),
                             dtype=torch.int32,
                             device=device)

    # Paged block tables: int32 physical block numbers drawn from the pool.
    # Columns beyond the sequence's allocation are unused padding (zeros in
    # vLLM's cached graph_block_tables).
    block_tables = torch.zeros((num_seqs, table_width),
                               dtype=torch.int32,
                               device=device)
    block_tables[:, :blocks_per_seq] = torch.randint(0,
                                                     num_gpu_blocks,
                                                     (num_seqs,
                                                      blocks_per_seq),
                                                     dtype=torch.int32,
                                                     device=device)

    # Sampled tokens for the queries only, shape (num_queries, 1), int64.
    sampled_token_ids = torch.randint(0,
                                      vocab_size, (num_queries, 1),
                                      dtype=torch.int64,
                                      device=device)

    input_tokens = torch.randint(0,
                                 vocab_size, (num_seqs, ),
                                 dtype=torch.int64,
                                 device=device)
    input_positions = (seq_lens.to(torch.int64) - 1).contiguous()
    block_number = torch.gather(block_tables.to(torch.int64), 1,
                                (input_positions // block_size).unsqueeze(1))
    slot_mapping = (block_number.squeeze(1) * block_size +
                    input_positions % block_size)

    return {
        "num_seqs": num_seqs,
        "num_queries": num_queries,
        "block_size": block_size,
        "input_tokens": input_tokens,
        "sampled_token_ids": sampled_token_ids,
        "input_positions": input_positions,
        "seq_lens": seq_lens,
        "slot_mapping": slot_mapping,
        "block_tables": block_tables,
    }
