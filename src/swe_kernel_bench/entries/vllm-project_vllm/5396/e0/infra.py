# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the per-tensor FP8 (e4m3) quantization kernel."""

from dataclasses import dataclass

import torch

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_size: int
    dtype: str


# Every shape below is [num_tokens, hidden_size], the shape of the activation
# tensor that Fp8LinearMethod.apply passes to scaled_fp8_quant
# (vllm/model_executor/layers/quantization/fp8.py:251-275 @ pr-5396).
#
#   * 11x11 fp16/bf16 are the PR's own unit-test case
#     (tests/quantization/test_fp8.py:31,51 @ pr-5396), chosen by the PR
#     because numel % 4 != 0 so the kernel's scalar tail path is exercised.
#   * The larger shapes are (m, k) pairs taken from the repo's own fp8 w8a8
#     quantization benchmark at the PR's base commit:
#     benchmarks/cutlass_benchmarks/w8a8_benchmarks.py:16 defines
#     DEFAULT_BATCH_SIZES = [1, 16, 32, 64, 128, 256, 512] (the m of the
#     `a = torch.randn((m, k)) * 5` activation built at line 35), and
#     benchmarks/cutlass_benchmarks/weight_shapes.py:12-36 supplies the k
#     (hidden) dims of the models it benchmarks: 4096 (Llama-2-7b-hf /
#     Mistral-7B-v0.1), 5120 (Llama-2-13b-hf), 8192 and 28672
#     (Llama-2-70b-hf), 11008 (Llama-2-7b-hf down_proj), 14336
#     (Mistral-7B-v0.1 down_proj).
FULL_WORKLOADS = [
    # PR unit-test shape (numel % 4 != 0 -> scalar tail path).
    Workload("t11_h11_fp16", num_tokens=11, hidden_size=11, dtype="float16"),
    Workload("t11_h11_bf16", num_tokens=11, hidden_size=11, dtype="bfloat16"),
    # m from DEFAULT_BATCH_SIZES x k from WEIGHT_SHAPES.
    Workload("t1_h4096_fp16", num_tokens=1, hidden_size=4096,
             dtype="float16"),
    Workload("t16_h4096_fp16", num_tokens=16, hidden_size=4096,
             dtype="float16"),
    Workload("t64_h5120_bf16", num_tokens=64, hidden_size=5120,
             dtype="bfloat16"),
    Workload("t128_h11008_fp16", num_tokens=128, hidden_size=11008,
             dtype="float16"),
    Workload("t256_h8192_bf16", num_tokens=256, hidden_size=8192,
             dtype="bfloat16"),
    Workload("t512_h14336_fp16", num_tokens=512, hidden_size=14336,
             dtype="float16"),
    Workload("t512_h28672_bf16", num_tokens=512, hidden_size=28672,
             dtype="bfloat16"),
]

QUICK_WORKLOADS = [
    Workload("t11_h11_fp16", num_tokens=11, hidden_size=11, dtype="float16"),
    Workload("t256_h8192_bf16", num_tokens=256, hidden_size=8192,
             dtype="bfloat16"),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = _DTYPES[workload.dtype]

    # Matches tests/quantization/test_fp8.py::test_scaled_fp8_quant: the *13
    # widens the range so values fall outside the e4m3 representable range and
    # the clamp in the kernel is exercised.
    x = (torch.randn(size=(workload.num_tokens, workload.hidden_size),
                     device=device) * 13).to(dtype)

    # Per-tensor scale, defined as in vllm::segmented_max_reduction:
    # absmax(input) / float8_e4m3::max().
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scale = (x.to(torch.float32).abs().max() / fp8_max).reshape(1)

    return {"input": x, "scale": scale}
