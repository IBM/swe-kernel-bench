# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the batch-invariant BMM path.

Shapes, tensor layouts and output buffers follow the two `torch.bmm` call sites
that the batch-invariant mode intercepts in vLLM's MLA attention backend
(vllm/v1/attention/backends/mla/common.py):

  * decode q up-projection (MLACommonImpl.forward, decode branch):
        decode_q_nope = decode_q_nope.transpose(0, 1)          # (B,N,P)->(N,B,P)
        W_UK_T        = W_UK.permute(1, 2, 0)                   # (L,N,P)->(N,P,L)
        decode_ql_nope = decode_q_nope.new_empty((N, B, L))
        torch.bmm(decode_q_nope, self.W_UK_T, out=decode_ql_nope)

  * v up-projection (MLACommonBaseImpl._v_up_proj):
        x    = x.view(-1, num_heads, kv_lora_rank).transpose(0, 1)  # (N,B,L)
        W_UV = W_UV.transpose(0, 1)                                # (L,N,V)->(N,L,V)
        out  = out.view(-1, num_heads, v_head_dim).transpose(0, 1)  # (N,B,V)
        torch.bmm(x, self.W_UV, out=out)

Both operands and (for the v projection) the output are therefore
*non-contiguous transposed views*, which both the pre-PR per-slice launcher and
the PR's batched kernel consume via explicit strides.

Dimensions are DeepSeek-V3.1's (the model the PR benchmarks): 128 attention
heads, kv_lora_rank L = 512, qk_nope_head_dim P = 128, v_head_dim V = 128, with
tensor parallel size 8 (`-tp 8` in the PR's benchmark command) -> N = 16 local
heads. The batch dimension of the GEMM is the number of local heads (16); M is
the number of decode tokens per step, i.e. the number of concurrently decoding
requests. The PR's serving benchmark peaks at 256 (256 prompts at
`--request-rate inf`, "Peak concurrent requests: 256.00", one decode token each);
the determinism tests exercised by the PR run much smaller batches — a single
needle prompt (M=1), `max_num_seqs=32` with 32 prompts (M=32), and batches drawn
uniformly from `max_batch_size // 2 .. max_batch_size` = 64..128 (M=100 stands in
for that range and is not a multiple of BLOCK_SIZE_M=128, so it exercises a
partial M tile). Model dtype is bfloat16.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    # kind selects which MLA call site's layout to reproduce: "q" or "v".
    kind: str
    N: int  # number of (local) attention heads -> bmm batch dimension
    B: int  # number of decode tokens -> bmm M dimension
    L: int = 512  # kv_lora_rank
    P: int = 128  # qk_nope_head_dim
    V: int = 128  # v_head_dim
    dtype: torch.dtype = torch.bfloat16


# DeepSeek-V3.1 @ TP8 (PR benchmark: 128 heads / tp 8 = 16 local heads).
# Decode-token counts (the GEMM's M): 1 (single-prompt baseline generation),
# 32 (max_num_seqs=32 determinism test), 100 (inside the 64..128 randomized
# batch range, partial M tile), 256 (peak concurrency of the PR's serving run).
FULL_WORKLOADS = [
    Workload("mla_q_up_ds31_tp8_h16_t1", kind="q", N=16, B=1),
    Workload("mla_v_up_ds31_tp8_h16_t1", kind="v", N=16, B=1),
    Workload("mla_q_up_ds31_tp8_h16_t32", kind="q", N=16, B=32),
    Workload("mla_v_up_ds31_tp8_h16_t32", kind="v", N=16, B=32),
    Workload("mla_q_up_ds31_tp8_h16_t100", kind="q", N=16, B=100),
    Workload("mla_v_up_ds31_tp8_h16_t100", kind="v", N=16, B=100),
    Workload("mla_q_up_ds31_tp8_h16_t256", kind="q", N=16, B=256),
    Workload("mla_v_up_ds31_tp8_h16_t256", kind="v", N=16, B=256),
]

QUICK_WORKLOADS = [
    Workload("mla_v_up_ds31_tp8_h16_t32", kind="v", N=16, B=32),
    Workload("mla_v_up_ds31_tp8_h16_t256", kind="v", N=16, B=256),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    dtype = workload.dtype
    N, B, L, P, V = workload.N, workload.B, workload.L, workload.P, workload.V

    if workload.kind == "q":
        # decode_q_nope: (B, N, P) -> transpose(0, 1) -> (N, B, P)
        decode_q = torch.randn(B, N, P, device=device, dtype=dtype)
        a = decode_q.transpose(0, 1)
        # W_UK: (L, N, P) -> permute(1, 2, 0) -> (N, P, L)
        W_UK = torch.randn(L, N, P, device=device, dtype=dtype)
        b = W_UK.permute(1, 2, 0)
        # decode_ql_nope = decode_q_nope.new_empty((N, B, L))
        out = a.new_empty((N, B, L))
    elif workload.kind == "v":
        # x: (B, N, L) -> transpose(0, 1) -> (N, B, L)
        x = torch.randn(B, N, L, device=device, dtype=dtype)
        a = x.transpose(0, 1)
        # W_UV: (L, N, V) -> transpose(0, 1) -> (N, L, V)
        W_UV = torch.randn(L, N, V, device=device, dtype=dtype)
        b = W_UV.transpose(0, 1)
        # out: (B, N * V) -> view(-1, N, V) -> transpose(0, 1) -> (N, B, V)
        out_flat = torch.empty(B, N * V, device=device, dtype=dtype)
        out = out_flat.view(-1, N, V).transpose(0, 1)
    else:
        raise ValueError(f"unknown workload kind {workload.kind!r}")

    return {"a": a, "b": b, "out": out}
