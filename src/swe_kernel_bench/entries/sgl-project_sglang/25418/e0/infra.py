# Upstream legal notices.
# Copyright 2023-2024 SGLang Team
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

from dataclasses import dataclass
from typing import Optional

import torch

DIM_NOPE = 448
DIM_ROPE = 64
TILE_SIZE = 64
NUM_SCALE_TILES = DIM_NOPE // TILE_SIZE  # 7
NOPE_ROPE_BYTES = DIM_NOPE + DIM_ROPE * 2  # 576
PADDED_SCALE_PER_TOKEN = NUM_SCALE_TILES + 1  # 8
WORKSPACE_DIM = DIM_NOPE + DIM_ROPE  # 512

fp8_dtype = torch.float8_e4m3fn


def _bytes_per_page(page_size: int) -> int:
    raw_bytes = page_size * (NOPE_ROPE_BYTES + PADDED_SCALE_PER_TOKEN)
    return ((raw_bytes + NOPE_ROPE_BYTES - 1) // NOPE_ROPE_BYTES) * NOPE_ROPE_BYTES


@dataclass
class Workload:
    name: str
    # page_size of the cache being gathered (SWA pool storage page size 256,
    # extra-key page size 256 // compress_ratio for the c4 / c128 caches, or 64
    # for the kernel's own self-test).
    page_size: int
    num_pages: int
    num_tokens: int
    # "page_runs": token ids form per-page contiguous runs, pages visited in
    #   scattered order — the shape of every production gather list (positional
    #   SWA unions, and page_table[k // P] * P + k % P for c4 / c128).
    # "uniform": token ids drawn uniformly over the whole cache, as the
    #   kernel's shipped self-test does.
    layout: str = "page_runs"
    # When set, the destination handed to the implementation is a slice of a
    # bf16 workspace of ``workspace_rows`` rows starting at
    # ``workspace_offset``, preallocated by generate_inputs (the production
    # call pattern: SparsePrefillChunkCache allocates one workspace holding
    # [compressed | swa] once, and the hot path passes the matching slice as
    # ``out``). 0 means "let the callee allocate its own output".
    workspace_rows: int = 0
    workspace_offset: int = 0


# Production geometry (from the PR's own benchmark command: DeepSeek-V4-Flash,
# 128k prefill, batch size 1, --chunked-prefill-size 8192 / 32768):
#   * page_size is hard-coded to 256 for DSv4, so
#       - SWA gather   page_size = swa pool storage page size    = 256
#       - c4 gather    page_size = 256 // 4                      = 64
#       - c128 gather  page_size = 256 // 128                    = 2
#   * SWA token count per chunk = min(seq_len, extend + SWA_WINDOW - 1)
#     = chunk + 127 for a 128k sequence (SWA_WINDOW = 128).
#   * c128 token count = num_reqs * (c128_page_size * max_pages)
#     = 1 * (2 * ceil(131072 / 256)) = 1024.
#   * c4 token count = num_reqs * (c4_page_size * max_pages)
#     = 1 * (64 * ceil(131072 / 256)) = 32768.
#   * num_pages is the footprint of that gather list (the request fills the
#     region of the cache it addresses), i.e. ceil(num_tokens / page_size).
_C128_TOKENS = 1024
_C4_TOKENS = 32768
_SWA_TOKENS_8K = 8192 + 127
_SWA_TOKENS_32K = 32768 + 127

FULL_WORKLOADS = [
    # The kernel's own self-test: page_size 64, 8 pages, 333 uniformly drawn
    # token ids, output allocated by the callee.
    Workload("selftest_p64_t333", page_size=64, num_pages=8, num_tokens=333,
             layout="uniform"),
    # c128 compressed region of a 128k chunked prefill, written into the
    # [0:n_compressed] prefix of the c128 workspace.
    Workload("c128_p2_t1024", page_size=2, num_pages=512,
             num_tokens=_C128_TOKENS, workspace_rows=_C128_TOKENS + _SWA_TOKENS_8K,
             workspace_offset=0),
    # SWA region of the same chunk (chunked-prefill 8192), written into the
    # [n_compressed:] suffix of that workspace.
    Workload("swa_p256_t8319", page_size=256, num_pages=(_SWA_TOKENS_8K + 255) // 256,
             num_tokens=_SWA_TOKENS_8K,
             workspace_rows=_C128_TOKENS + _SWA_TOKENS_8K,
             workspace_offset=_C128_TOKENS),
    # SWA region with --chunked-prefill-size 32768.
    Workload("swa_p256_t32895", page_size=256,
             num_pages=(_SWA_TOKENS_32K + 255) // 256, num_tokens=_SWA_TOKENS_32K,
             workspace_rows=_C4_TOKENS + _SWA_TOKENS_32K,
             workspace_offset=_C4_TOKENS),
    # c4 compressed region of a 128k prefill (64 contiguous tokens per page).
    Workload("c4_p64_t32768", page_size=64, num_pages=_C4_TOKENS // 64,
             num_tokens=_C4_TOKENS, workspace_rows=_C4_TOKENS + _SWA_TOKENS_32K,
             workspace_offset=0),
]

QUICK_WORKLOADS = [
    Workload("selftest_p64_t333", page_size=64, num_pages=8, num_tokens=333,
             layout="uniform"),
    Workload("swa_p256_t8319", page_size=256, num_pages=(_SWA_TOKENS_8K + 255) // 256,
             num_tokens=_SWA_TOKENS_8K,
             workspace_rows=_C128_TOKENS + _SWA_TOKENS_8K,
             workspace_offset=_C128_TOKENS),
]


def _quantize_paged_cache(num_pages: int, page_size: int, device: str):
    """Build a v4 paged quantized KV cache the way the production writer does.

    Mirrors ``quant_to_nope_fp8_rope_bf16_pack_triton`` (per-64-element ue8m0
    scaling of the nope half, bf16 rope tail) followed by ``set_k_and_s``'s
    byte packing: per page, all tokens' 576 nope+rope bytes, then all tokens'
    8-byte-padded scale records.
    """
    num_slots = num_pages * page_size
    bytes_per_page = _bytes_per_page(page_size)

    k_bf16 = torch.randn(
        (num_slots, DIM_NOPE + DIM_ROPE), dtype=torch.bfloat16, device=device
    )

    nope = (
        k_bf16[:, :DIM_NOPE]
        .to(torch.float32)
        .view(num_slots, NUM_SCALE_TILES, TILE_SIZE)
    )
    rope = k_bf16[:, DIM_NOPE:].contiguous()

    fp8_max = torch.finfo(fp8_dtype).max
    fp8_min = torch.finfo(fp8_dtype).min
    max_abs = nope.abs().amax(dim=-1).clamp_min(1e-8)
    ceil_log2 = torch.ceil(torch.log2(max_abs / fp8_max))
    scale_pow2 = torch.exp2(ceil_log2)
    nope_fp8 = (
        (nope / scale_pow2[..., None]).clamp(fp8_min, fp8_max).to(fp8_dtype)
    ).reshape(num_slots, DIM_NOPE)
    scale_u8 = (ceil_log2.to(torch.int32) + 127).to(torch.uint8)

    # Pack into the paged byte layout. Build the two per-page byte blocks as
    # contiguous tensors first, then copy them into the page buffer by slice.
    data_bytes = torch.empty(
        (num_pages, page_size, NOPE_ROPE_BYTES), dtype=torch.uint8, device=device
    )
    data_bytes[:, :, :DIM_NOPE] = nope_fp8.view(torch.uint8).reshape(
        num_pages, page_size, DIM_NOPE
    )
    data_bytes[:, :, DIM_NOPE:] = rope.view(torch.uint8).reshape(
        num_pages, page_size, DIM_ROPE * 2
    )

    scale_bytes = torch.zeros(
        (num_pages, page_size, PADDED_SCALE_PER_TOKEN),
        dtype=torch.uint8,
        device=device,
    )
    scale_bytes[:, :, :NUM_SCALE_TILES] = scale_u8.reshape(
        num_pages, page_size, NUM_SCALE_TILES
    )

    buf = torch.zeros((num_pages, bytes_per_page), dtype=torch.uint8, device=device)
    data_end = page_size * NOPE_ROPE_BYTES
    buf[:, :data_end] = data_bytes.reshape(num_pages, data_end)
    scale_end = data_end + page_size * PADDED_SCALE_PER_TOKEN
    buf[:, data_end:scale_end] = scale_bytes.reshape(
        num_pages, page_size * PADDED_SCALE_PER_TOKEN
    )

    return buf


def _page_run_token_ids(
    num_tokens: int, page_size: int, num_pages: int, device: str
) -> torch.Tensor:
    """Token ids as per-page contiguous runs over a scattered page order.

    Every production gather list has this shape:
      * ``build_swa_token_ids`` walks a contiguous positional range
        ``[seq_len - gather_len, seq_len)`` through ``req_to_token`` and
        ``full_to_swa``; both mappings are page-granular, so positions inside a
        page land on consecutive cache slots while pages themselves come from
        the allocator's free list in no particular order.
      * ``ensure_c4`` / ``_init_compressed_attn_metadata_kernel`` build
        ``page_table[k // P] * P + (k % P)`` — literally P consecutive slots per
        page-table entry, with the page-table entries scattered over the pool.
    """
    num_needed = (num_tokens + page_size - 1) // page_size
    pages = torch.randperm(num_pages, device=device)[:num_needed].to(torch.int32)
    ids = (
        pages[:, None] * page_size
        + torch.arange(page_size, device=device, dtype=torch.int32)[None, :]
    ).reshape(-1)
    return ids[:num_tokens].contiguous()


def _out_slice(workload: Workload, device: str) -> Optional[torch.Tensor]:
    """One preallocated workspace and the destination slice inside it.

    Mirrors SparsePrefillChunkCache: the whole [compressed | swa] bf16
    workspace is allocated up front (here: outside the timed call), and the
    dequantize call only writes the rows of its own region.
    """
    if workload.workspace_rows <= 0:
        return None
    workspace = torch.empty(
        (workload.workspace_rows, 1, WORKSPACE_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    start = workload.workspace_offset
    return workspace[start : start + workload.num_tokens]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    quant_k_cache = _quantize_paged_cache(
        workload.num_pages, workload.page_size, device
    )
    if workload.layout == "uniform":
        page_table_1_flattened = torch.randint(
            0,
            workload.num_pages * workload.page_size,
            (workload.num_tokens,),
            dtype=torch.int32,
            device=device,
        )
    else:
        page_table_1_flattened = _page_run_token_ids(
            workload.num_tokens, workload.page_size, workload.num_pages, device
        )
    # Two workspaces of identical geometry: the reference writes into its slice
    # and the implementation under test into its own, so the two results never
    # alias (the driver hands the same input dict to both). Both are allocated
    # here, outside the timed call, exactly as the production workspace is.
    return {
        "quant_k_cache": quant_k_cache,
        "page_table_1_flattened": page_table_1_flattened,
        "page_size": workload.page_size,
        "source_out": _out_slice(workload, device),
        "target_out": _out_slice(workload, device),
    }
