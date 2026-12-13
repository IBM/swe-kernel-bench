# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for reshape_and_cache_flash.

Shapes follow the PR's own benchmark harness
(benchmarks/kernels/benchmark_reshape_and_cache_flash.py: num_heads=128,
head_size=128, block_size=16, num_blocks=128*512, dtype=bfloat16,
kv_cache_dtype in {auto, fp8}, layouts NHD and HND, num_tokens sweeping powers
of two) and the kernel's unit test (tests/kernels/attention/test_cache.py:
num_heads=8, head_size in {64, 80, 120, 256}, block_size in {8, 16, 32},
num_blocks 1024//2, kv_cache_dtype in {auto, fp8}).
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    num_heads: int
    head_size: int
    block_size: int
    num_blocks: int
    layout: str          # "NHD" or "HND"
    dtype: torch.dtype
    kv_cache_dtype: str  # "auto" or "fp8"


# The PR benchmark fixes num_heads=128, head_size=128, block_size=16,
# num_blocks=128*512 (--num-blocks default) and bf16, and sweeps num_tokens over
# powers of two for both cache layouts and both kv-cache dtypes.
_BENCH = dict(num_heads=128, head_size=128, block_size=16, num_blocks=128 * 512,
              dtype=torch.bfloat16)

# A smaller-cache variant of the same benchmark configuration: every parameter is
# the PR benchmark's except num_blocks, which is reduced so the cache fits
# alongside a second copy of itself on a single device.
_BENCH_SMALL = dict(_BENCH, num_blocks=8192)

FULL_WORKLOADS = [
    Workload(
        name=f"bench_t{n}_{layout}_{kv}",
        num_tokens=n,
        layout=layout,
        kv_cache_dtype=kv,
        **_BENCH,
    )
    for kv in ("auto", "fp8")
    for layout in ("NHD", "HND")
    for n in (8, 128, 512, 2048, 8192, 32768)
] + [
    Workload(
        name=f"bench_small_t{n}_{layout}_{kv}",
        num_tokens=n,
        layout=layout,
        kv_cache_dtype=kv,
        **_BENCH_SMALL,
    )
    for kv in ("auto", "fp8")
    for layout in ("NHD", "HND")
    for n in (8, 512, 8192, 32768)
] + [
    # Unit-test shapes: smaller head count, non-power-of-two head sizes that
    # exercise the alignment prefix/tail paths, and block_size 8/32.
    Workload("test_h8_d80_b8_NHD", num_tokens=21, num_heads=8, head_size=80,
             block_size=8, num_blocks=512, layout="NHD", dtype=torch.bfloat16,
             kv_cache_dtype="auto"),
    Workload("test_h8_d120_b32_HND", num_tokens=21, num_heads=8, head_size=120,
             block_size=32, num_blocks=512, layout="HND", dtype=torch.bfloat16,
             kv_cache_dtype="auto"),
    Workload("test_h8_d64_b16_NHD_fp16", num_tokens=21, num_heads=8, head_size=64,
             block_size=16, num_blocks=512, layout="NHD", dtype=torch.float16,
             kv_cache_dtype="auto"),
    Workload("test_h8_d256_b16_HND_fp32", num_tokens=21, num_heads=8, head_size=256,
             block_size=16, num_blocks=512, layout="HND", dtype=torch.float32,
             kv_cache_dtype="auto"),
    # fp8 kv-cache test shapes (head_size must be a multiple of 16 for fp8).
    Workload("test_h8_d64_b16_NHD_fp8", num_tokens=21, num_heads=8, head_size=64,
             block_size=16, num_blocks=512, layout="NHD", dtype=torch.bfloat16,
             kv_cache_dtype="fp8"),
    Workload("test_h8_d256_b16_HND_fp8", num_tokens=21, num_heads=8, head_size=256,
             block_size=16, num_blocks=512, layout="HND", dtype=torch.float16,
             kv_cache_dtype="fp8"),
]

QUICK_WORKLOADS = [
    Workload(name="bench_small_t512_NHD_auto", num_tokens=512, layout="NHD",
             kv_cache_dtype="auto", **_BENCH_SMALL),
    Workload(name="bench_small_t512_HND_fp8", num_tokens=512, layout="HND",
             kv_cache_dtype="fp8", **_BENCH_SMALL),
    Workload("test_h8_d120_b32_HND", num_tokens=21, num_heads=8, head_size=120,
             block_size=32, num_blocks=512, layout="HND", dtype=torch.bfloat16,
             kv_cache_dtype="auto"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    w = workload
    # key / value are [num_tokens, num_heads, head_size] standard normals, as in
    # the PR benchmark (torch.randn / torch.randn_like).
    key = torch.randn(w.num_tokens, w.num_heads, w.head_size,
                      dtype=w.dtype, device=device)
    value = torch.randn_like(key)

    # Each token gets a distinct slot drawn without replacement from the cache,
    # matching random.sample(range(num_slots), num_tokens) in the benchmark.
    num_slots = w.block_size * w.num_blocks
    assert w.num_tokens <= num_slots
    slot_mapping = torch.randperm(num_slots, device=device,
                                  dtype=torch.int64)[: w.num_tokens]

    # KV caches, as create_kv_caches_with_random_flash builds them: one combined
    # [num_blocks, 2, block_size, num_heads, head_size] allocation (physically
    # permuted to (0, 1, 3, 2, 4) for HND), filled uniform_(-scale, scale), then
    # sliced into the key and value caches. Both caches are therefore views into
    # a single buffer, so block_stride is 2x the per-cache block span and the
    # HND views carry head_stride != head_size.
    generic_shape = (w.num_blocks, 2, w.block_size, w.num_heads, w.head_size)
    stride_order = (0, 1, 2, 3, 4) if w.layout == "NHD" else (0, 1, 3, 2, 4)
    alloc_shape = tuple(generic_shape[i] for i in stride_order)
    scale = w.head_size**-0.5
    # get_kv_cache_torch_dtype maps kv_cache_dtype "fp8" to torch.uint8 (the
    # cache stores raw fp8 bytes); "auto" keeps the model dtype.
    cache_dtype = torch.uint8 if w.kv_cache_dtype == "fp8" else w.dtype
    kv_cache = torch.empty(alloc_shape, dtype=cache_dtype, device=device)
    kv_cache = kv_cache.permute(*stride_order)
    if w.kv_cache_dtype == "fp8":
        # _generate_random_fp8: fill a float16 temporary uniformly and convert to
        # fp8, so the bytes are valid finite e4m3 values rather than NaNs. Done
        # block-chunk at a time so the float16 temporary stays small (the full
        # cache can be tens of GiB).
        per_block = 2 * w.block_size * w.num_heads * w.head_size
        chunk = max(1, (128 * 1024 * 1024) // (per_block * 2))
        for start in range(0, w.num_blocks, chunk):
            dst = kv_cache[start:start + chunk]
            tmp = torch.empty(dst.shape, dtype=torch.float16, device=device)
            tmp.uniform_(-scale, scale)
            dst.copy_(tmp.to(torch.float8_e4m3fn).view(torch.uint8))
            del tmp
    else:
        kv_cache.uniform_(-scale, scale)
    key_cache = kv_cache[:, 0]
    value_cache = kv_cache[:, 1]

    # Per-kernel scaling factors for fp8 conversion, as the PR benchmark and the
    # unit test compute them: (key.amax() / 64.0).to(torch.float32).
    k_scale = (key.amax() / 64.0).to(torch.float32).reshape(1)
    v_scale = (value.amax() / 64.0).to(torch.float32).reshape(1)

    return {
        "key": key,
        "value": value,
        "key_cache": key_cache,
        "value_cache": value_cache,
        "slot_mapping": slot_mapping,
        "kv_cache_dtype": w.kv_cache_dtype,
        "k_scale": k_scale,
        "v_scale": v_scale,
    }
