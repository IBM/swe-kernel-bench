# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the fused RMSNorm + static FP8 quant kernel.

Shapes come from tests/kernels/core/test_layernorm.py
(NUM_TOKENS = [7, 83, 4096], HIDDEN_SIZES = [8, 768, 769, 5120, 5125, 8192],
quant_scale in [0.01, 1.0, 10.0], DTYPES = [half, bfloat16, float]) and from
benchmarks/kernels/benchmark_rmsnorm.py (bfloat16, hidden_size = head_num * 128
for head_num in [32, 48], num_tokens = batch_size * seq_len for
batch_size in [1, 4, 16, 64] and seq_len in [64 .. 1024]).
"""

from dataclasses import dataclass

import torch

_DTYPES = {
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "float": torch.float32,
}


@dataclass
class Workload:
    name: str
    num_tokens: int
    hidden_size: int
    dtype: str = "bfloat16"
    quant_scale: float = 1.0
    strided_input: bool = False
    epsilon: float = 1e-6


FULL_WORKLOADS = [
    # benchmark_rmsnorm.py shapes (bfloat16, head_num * 128)
    Workload("bf16_t64_h4096", num_tokens=64, hidden_size=4096),
    Workload("bf16_t512_h4096", num_tokens=512, hidden_size=4096),
    Workload("bf16_t4096_h4096", num_tokens=4096, hidden_size=4096),
    Workload("bf16_t65536_h4096", num_tokens=65536, hidden_size=4096),
    Workload("bf16_t512_h6144", num_tokens=512, hidden_size=6144),
    Workload("bf16_t16384_h6144", num_tokens=16384, hidden_size=6144),
    # test_layernorm.py shapes / dtypes / quant scales
    Workload("bf16_t7_h768", num_tokens=7, hidden_size=768),
    Workload("bf16_t83_h5120", num_tokens=83, hidden_size=5120),
    Workload("bf16_t4096_h8192", num_tokens=4096, hidden_size=8192),
    Workload("fp16_t4096_h5120", num_tokens=4096, hidden_size=5120, dtype="half"),
    Workload("fp32_t4096_h5120", num_tokens=4096, hidden_size=5120, dtype="float"),
    # odd hidden sizes: gcd(16 / sizeof(scalar_t), hidden_size) == 1
    Workload("bf16_t4096_h769", num_tokens=4096, hidden_size=769),
    Workload("bf16_t4096_h5125", num_tokens=4096, hidden_size=5125),
    # strided (non-contiguous) input rows, as in the test's strided_input=True
    Workload(
        "bf16_t4096_h5120_strided",
        num_tokens=4096,
        hidden_size=5120,
        strided_input=True,
    ),
    # other quant scales exercised by the test
    Workload(
        "bf16_t4096_h4096_s0.01",
        num_tokens=4096,
        hidden_size=4096,
        quant_scale=0.01,
    ),
    Workload(
        "bf16_t4096_h4096_s10",
        num_tokens=4096,
        hidden_size=4096,
        quant_scale=10.0,
    ),
]

QUICK_WORKLOADS = [
    Workload("bf16_t512_h4096", num_tokens=512, hidden_size=4096),
    Workload("bf16_t7_h768", num_tokens=7, hidden_size=768),
    Workload("bf16_t4096_h769", num_tokens=4096, hidden_size=769),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = _DTYPES[workload.dtype]
    hidden_size = workload.hidden_size
    num_tokens = workload.num_tokens

    # tests/kernels/core/test_layernorm.py::test_fused_rms_norm_quant
    weight = torch.empty(hidden_size, dtype=dtype, device=device).normal_(
        mean=1.0, std=0.1
    )
    scale = 1 / (2 * hidden_size)
    last_dim = 2 * hidden_size if workload.strided_input else hidden_size
    x_base = torch.randn(num_tokens, last_dim, dtype=dtype, device=device)
    x = x_base[..., :hidden_size]
    x *= scale

    out = torch.empty(
        num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device=device
    )
    quant_scale_t = torch.tensor(
        workload.quant_scale, dtype=torch.float32, device=device
    )

    return {
        "out": out,
        "input": x,
        "weight": weight,
        "scale": quant_scale_t,
        "epsilon": workload.epsilon,
    }
