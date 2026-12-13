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
    B: int          # number of decode sequences (one token each, T=1)
    H: int          # number of QK heads
    HV: int         # number of value heads (must be divisible by H)
    K: int          # QK head dim
    V: int          # value head dim
    num_state_slots: int  # slots in the paged SSM state cache (one per sequence)
    dtype: torch.dtype = torch.bfloat16
    strided_mixed_qkv: bool = False


# Head/dim configuration, dtypes and the contiguous/strided mixed_qkv sweep all
# come from tests/kernels/test_fused_recurrent_packed_decode.py added by the PR
# (B=32, H=4, HV=8, K=128, V=128, fp16/bf16/fp32, a [B, qkv_dim+64] projection
# sliced to [:, :qkv_dim] for the strided case, one state slot per sequence).
# The B=800 case keeps that head configuration and only scales the decode batch
# to the peak concurrent request count of the PR's own serving benchmark
# ("Peak concurrent requests: 800.00", bfloat16 serving run).
FULL_WORKLOADS = [
    Workload("B32_H4_HV8_K128_V128_bf16", B=32, H=4, HV=8, K=128, V=128,
             num_state_slots=32, dtype=torch.bfloat16),
    Workload("B32_H4_HV8_K128_V128_fp16", B=32, H=4, HV=8, K=128, V=128,
             num_state_slots=32, dtype=torch.float16),
    Workload("B32_H4_HV8_K128_V128_fp32", B=32, H=4, HV=8, K=128, V=128,
             num_state_slots=32, dtype=torch.float32),
    Workload("B32_H4_HV8_K128_V128_bf16_strided", B=32, H=4, HV=8, K=128, V=128,
             num_state_slots=32, dtype=torch.bfloat16, strided_mixed_qkv=True),
    Workload("B800_H4_HV8_K128_V128_bf16", B=800, H=4, HV=8, K=128, V=128,
             num_state_slots=800, dtype=torch.bfloat16),
]

QUICK_WORKLOADS = [
    Workload("B32_H4_HV8_K128_V128_bf16", B=32, H=4, HV=8, K=128, V=128,
             num_state_slots=32, dtype=torch.bfloat16),
    Workload("B800_H4_HV8_K128_V128_bf16", B=800, H=4, HV=8, K=128, V=128,
             num_state_slots=800, dtype=torch.bfloat16),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    B, H, HV, K, V = workload.B, workload.H, workload.HV, workload.K, workload.V
    dtype = workload.dtype
    qkv_dim = 2 * (H * K) + (HV * V)

    if workload.strided_mixed_qkv:
        # Packed view into a larger projection buffer: stride(0) > shape[1].
        proj = torch.randn((B, qkv_dim + 64), device=device, dtype=dtype)
        mixed_qkv = proj[:, :qkv_dim]
    else:
        mixed_qkv = torch.randn((B, qkv_dim), device=device, dtype=dtype)

    a = torch.randn((B, HV), device=device, dtype=dtype)
    b = torch.randn((B, HV), device=device, dtype=dtype)
    A_log = torch.randn((HV,), device=device, dtype=dtype)
    dt_bias = torch.randn((HV,), device=device, dtype=dtype)

    # Continuous-batching slot indices into the paged SSM state cache: one
    # distinct slot per decode sequence.
    ssm_state_indices = torch.arange(B, device=device, dtype=torch.int32)

    ssm_state = torch.randn(
        (workload.num_state_slots, HV, V, K), device=device, dtype=dtype
    )

    # Matches the `torch.zeros` output buffer allocated in
    # Qwen3NextGatedDeltaNet.forward before the core-attention custom op.
    core_attn_out = torch.zeros((B, HV, V), device=device, dtype=dtype)

    # Uniform decode: one token per sequence.
    cu_seqlens = torch.arange(B + 1, device=device, dtype=torch.int32)

    return {
        "mixed_qkv": mixed_qkv,
        "a": a,
        "b": b,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "scale": K**-0.5,
        "ssm_state": ssm_state,
        "core_attn_out": core_attn_out,
        "ssm_state_indices": ssm_state_indices,
        "cu_seqlens": cu_seqlens,
        "head_k_dim": K,
        "head_v_dim": V,
    }
