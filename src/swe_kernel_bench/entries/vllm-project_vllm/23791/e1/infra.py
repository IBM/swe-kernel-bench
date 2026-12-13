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
    kv_lora_rank: int
    qk_rope_head_dim: int
    block_size: int
    num_blocks: int
    max_seq_len: int
    batch_size: int
    dtype: torch.dtype
    seq_starts: str  # "none" | "aligned" | "unaligned"


FULL_WORKLOADS = [
    # Shapes/dtype of tests/kernels/attention/test_cache.py::test_cp_gather_cache_mla
    Workload(
        "mla_b8_seq512_fp32_nostarts",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=16,
        num_blocks=1024,
        max_seq_len=512,
        batch_size=8,
        dtype=torch.float32,
        seq_starts="none",
    ),
    # Same shapes with block-aligned starting slots: the chunked-context starts of the
    # DCP consumer when the chunk size is a multiple of the page size.
    Workload(
        "mla_b8_seq512_fp32_aligned_starts",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=16,
        num_blocks=1024,
        max_seq_len=512,
        batch_size=8,
        dtype=torch.float32,
        seq_starts="aligned",
    ),
    # Starting slots that are not multiples of block_size, i.e. chunk starts divided by
    # the DCP world size, which is what this kernel exists to support.
    Workload(
        "mla_b8_seq512_fp32_unaligned_starts",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_size=16,
        num_blocks=1024,
        max_seq_len=512,
        batch_size=8,
        dtype=torch.float32,
        seq_starts="unaligned",
    ),
]

QUICK_WORKLOADS = [FULL_WORKLOADS[0], FULL_WORKLOADS[2]]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    entry_size = workload.kv_lora_rank + workload.qk_rope_head_dim

    src_cache = torch.zeros(
        workload.num_blocks,
        workload.block_size,
        entry_size,
        dtype=workload.dtype,
        device=device,
    )
    src_cache.copy_(torch.randn(*src_cache.shape, device=device, dtype=workload.dtype))

    seq_len_tensor = torch.randint(
        0, workload.max_seq_len + 1, (workload.batch_size,), device=device
    )

    block_size = workload.block_size
    if workload.seq_starts == "none":
        seq_starts = None
    elif workload.seq_starts == "aligned":
        # chunk_idx * chunk_size with a page-size aligned chunk size
        seq_starts = (
            torch.arange(workload.batch_size, dtype=torch.int32, device=device)
            % 4
        ) * (4 * block_size)
    else:
        # chunk starts split across the context-parallel ranks: 13 + (17 * req) % page
        seq_starts = torch.tensor(
            [13 + (17 * b) % block_size for b in range(workload.batch_size)],
            dtype=torch.int32,
            device=device,
        )

    total_tokens = int(seq_len_tensor.sum().item())
    cu_seq_lens = torch.empty(
        (workload.batch_size + 1), dtype=torch.int32, device=device
    )
    cu_seq_lens[0] = 0
    cu_seq_lens[1:] = seq_len_tensor.cumsum(dim=0).to(dtype=torch.int32)

    block_table = torch.empty(
        (workload.batch_size, workload.num_blocks), dtype=torch.int32, device=device
    )
    for b in range(workload.batch_size):
        block_table[b, :] = torch.randperm(workload.num_blocks, device=device)

    dst = torch.zeros(
        (total_tokens, entry_size), dtype=src_cache.dtype, device=device
    )

    return {
        "src_cache": src_cache,
        "dst": dst,
        "block_table": block_table,
        "cu_seq_lens": cu_seq_lens,
        "batch_size": workload.batch_size,
        "seq_starts": seq_starts,
    }
