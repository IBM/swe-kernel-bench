# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""Workloads for the fused-MoE INT4 weight-only-quantized grouped GEMM.

Shapes/dtypes follow `tests/kernels/test_moe.py::test_fused_moe_wn16`
(m in {1, 32}, n in {128, 1024, 2048}, k in {128, 1024}, e in {8, 64},
topk in {2, 6}, group_size in {64, 128}, has_zp in {True, False},
weight_bits == 4, dtype in {fp16, bf16}), restricted to the combinations the
CUDA path is dispatched for (bit == 4, group_size in {32, 64, 128} and
num_valid_tokens / num_experts <= 6), plus the deepseek-v3-awq decode batch
sizes of the PR's own tokens/s table (bs = 1 / 8 / 64 on 8xA100).

Every launch parameter each implementation receives (BLOCK_SIZE_M for the
token/expert alignment, and BLOCK_SIZE_N / BLOCK_SIZE_K for the GEMM tiles) is
derived here by the production selection logic of the two paths, so both sides
run the configuration they would be launched with in vLLM.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    m: int                 # number of tokens
    n: int                 # GEMM output dim
    k: int                 # GEMM input dim
    e: int                 # number of experts
    topk: int              # routing top_k
    is_down: bool          # True for the w2 (down-projection) GEMM call
    group_size: int
    has_zp: bool
    dtype: torch.dtype


FULL_WORKLOADS = [
    # --- test_fused_moe_wn16 combinations satisfying the CUDA dispatch guard
    Workload("m1_n128_k128_e8_top2_g128_zp_fp16", m=1, n=128, k=128, e=8,
             topk=2, is_down=False, group_size=128, has_zp=True,
             dtype=torch.float16),
    Workload("m1_n2048_k1024_e64_top6_g128_nozp_fp16", m=1, n=2048, k=1024,
             e=64, topk=6, is_down=False, group_size=128, has_zp=False,
             dtype=torch.float16),
    Workload("m1_n1024_k1024_e64_top2_g64_zp_bf16", m=1, n=1024, k=1024, e=64,
             topk=2, is_down=False, group_size=64, has_zp=True,
             dtype=torch.bfloat16),
    Workload("m32_n2048_k1024_e64_top2_g128_zp_fp16", m=32, n=2048, k=1024,
             e=64, topk=2, is_down=False, group_size=128, has_zp=True,
             dtype=torch.float16),
    Workload("m32_n1024_k1024_e64_top6_g64_nozp_fp16", m=32, n=1024, k=1024,
             e=64, topk=6, is_down=False, group_size=64, has_zp=False,
             dtype=torch.float16),
    # the w2 (down-projection) call of the same layer: top_k folded into M and
    # the routed weight applied inside the GEMM
    Workload("m32_down_n1024_k2048_e64_top2_g128_zp_fp16", m=32, n=1024,
             k=2048, e=64, topk=2, is_down=True, group_size=128, has_zp=True,
             dtype=torch.float16),
    # --- deepseek-v3-awq decode, the model the PR's tokens/s table was
    #     measured on (8xA100, i.e. tensor_parallel_size=8).  DeepSeek-V3:
    #     hidden_size 7168, moe_intermediate_size 2048, n_routed_experts 256,
    #     num_experts_per_tok 8, awq group_size 128.  With TP=8 the FusedMoE
    #     layer shards the intermediate dim, so each rank holds all 256
    #     experts with a local intermediate of 2048 / 8 = 256:
    #       w1 (gate+up, fused): (256, 2 * 256, 7168) -> n = 512, k = 7168
    #       w2 (down):           (256, 7168, 256)     -> n = 7168, k = 256
    Workload("ds_v3_tp8_bs1_up_fp16", m=1, n=512, k=7168, e=256, topk=8,
             is_down=False, group_size=128, has_zp=True, dtype=torch.float16),
    Workload("ds_v3_tp8_bs1_down_fp16", m=1, n=7168, k=256, e=256, topk=8,
             is_down=True, group_size=128, has_zp=True, dtype=torch.float16),
    Workload("ds_v3_tp8_bs8_up_fp16", m=8, n=512, k=7168, e=256, topk=8,
             is_down=False, group_size=128, has_zp=True, dtype=torch.float16),
    Workload("ds_v3_tp8_bs8_down_bf16", m=8, n=7168, k=256, e=256, topk=8,
             is_down=True, group_size=128, has_zp=True, dtype=torch.bfloat16),
    Workload("ds_v3_tp8_bs64_up_fp16", m=64, n=512, k=7168, e=256, topk=8,
             is_down=False, group_size=128, has_zp=True, dtype=torch.float16),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[0],
    FULL_WORKLOADS[2],
    FULL_WORKLOADS[3],
]


def _get_moe_wna16_cuda_block_config(num_valid_tokens: int, size_k: int,
                                     size_n: int, num_experts: int,
                                     group_size: int, real_top_k: int,
                                     block_size_m: int):
    """BLOCK_SIZE_N / BLOCK_SIZE_K the CUDA path is launched with, as selected
    by vLLM for a wna16 MoE GEMM of these dimensions.
    """
    block_size_n = 128
    block_size_k = 128
    if block_size_k <= group_size:
        block_size_k = group_size

    num_n_blocks = size_k // block_size_k
    num_k_blocks = size_n // block_size_k
    num_m_blocks = (num_valid_tokens + block_size_m - 1) / block_size_m + \
        num_experts
    if num_valid_tokens // real_top_k <= block_size_m:
        num_m_blocks = min(num_m_blocks, num_valid_tokens)
    num_blocks = num_m_blocks * num_n_blocks * num_k_blocks

    if size_k % 256 == 0 and num_blocks >= 256 and block_size_k < 256:
        block_size_k = 256
        num_blocks = num_blocks // (256 // block_size_k)

    if num_m_blocks <= 16 and size_k % (block_size_k * 2) == 0 and \
            size_k % (block_size_k * 2) == 0 and block_size_k <= 512 and \
            num_blocks >= 512:
        block_size_k = block_size_k * 2
        num_blocks = num_blocks // 2

    if num_blocks > 1024:
        block_size_n = 256
        num_n_blocks = num_n_blocks // 2
        num_blocks = num_blocks // 2

    if size_n <= 1024 and num_blocks >= 1024:
        block_size_n = 1024

    return block_size_n, block_size_k


def _get_triton_default_config(M: int, E: int):
    """BLOCK_SIZE_M / BLOCK_SIZE_N / BLOCK_SIZE_K the Triton wna16 path is
    launched with, from the default MoE config (one config per layer, derived
    from the number of tokens M and the expert count E, and used for both the
    w1 and the w2 GEMM of that layer).
    """
    if M <= E:
        return 16, 32, 64
    return 64, 64, 32


def _make_int4_expert_weights(e: int, n: int, k: int, group_size: int,
                              has_zp: bool, dtype: torch.dtype, device: str):
    """Draw random expert weights and 4-bit group-quantize them, producing the
    layout invoke_fused_moe_kernel expects:

      qweight (e, n, k // 2) uint8, two 4-bit values packed along k
              (low nibble = even k)
      scales  (e, n, k // group_size), same dtype as the activations
      qzeros  (e, n // 2, k // group_size) uint8, two 4-bit zero-points packed
              along n (low nibble = even n)

    The quantization itself follows quant_utils.py::quantize_weights with
    quant_type uint4 (has_zp=True: values in [0, 15] with explicit zero-points)
    or uint4b8 (has_zp=False: values in [-8, 7] with the bias of 8 folded into
    the stored value), and the packing follows the loop in
    tests/kernels/test_moe.py::test_fused_moe_wn16.  The math is per (n, group)
    exactly as in the reference; experts are processed in chunks only to bound
    the transient fp32 memory.
    """
    num_groups = k // group_size
    qweight = torch.empty((e, n, k // 2), device=device, dtype=torch.uint8)
    scales = torch.empty((e, n, num_groups), device=device, dtype=dtype)
    qzeros = (torch.empty((e, n // 2, num_groups), device=device,
                          dtype=torch.uint8) if has_zp else None)

    # keep each chunk's fp32 working set around 2**26 elements
    chunk = max(1, min(e, (1 << 26) // max(1, n * k)))
    for lo in range(0, e, chunk):
        hi = min(e, lo + chunk)
        qw, sc, qz = _quantize_int4_chunk(hi - lo, n, k, group_size, has_zp,
                                          dtype, device)
        qweight[lo:hi] = qw
        scales[lo:hi] = sc
        if has_zp:
            qzeros[lo:hi] = qz

    return qweight, scales, qzeros


def _quantize_int4_chunk(e: int, n: int, k: int, group_size: int, has_zp: bool,
                         dtype: torch.dtype, device: str):
    if has_zp:
        max_q_val, min_q_val = 15, 0
    else:
        max_q_val, min_q_val = 7, -8

    num_groups = k // group_size
    w = torch.randn((e, n, k), device=device, dtype=dtype) / 10
    wg = w.float().reshape(e, n, num_groups, group_size)

    max_val = wg.amax(dim=-1, keepdim=True)
    min_val = wg.amin(dim=-1, keepdim=True)

    if has_zp:
        w_s = (max_val - min_val).clamp(min=1e-5) / max_q_val
        w_zp = torch.round(torch.abs(min_val / w_s)).clamp(
            min_q_val, max_q_val).to(torch.int32)
    else:
        w_s = torch.max(abs(max_val / max_q_val), abs(min_val / min_q_val))
        w_zp = None

    w_q = torch.round(wg / w_s).to(torch.int32) + (w_zp if has_zp else 0)
    w_q = torch.clamp(w_q, min_q_val, max_q_val)
    if not has_zp:
        # uint4b8 stores value + 8
        w_q = w_q + 8

    w_q = w_q.reshape(e, n, k).to(torch.uint8)
    scales = w_s.reshape(e, n, num_groups).to(dtype).contiguous()

    qweight = (w_q[:, :, 1::2] * 16 + w_q[:, :, ::2]).contiguous()

    if has_zp:
        z = w_zp.reshape(e, n, num_groups).to(torch.uint8)
        qzeros = (z[:, 1::2, :] * 16 + z[:, ::2, :]).contiguous()
    else:
        qzeros = None

    return qweight, scales, qzeros


def _moe_align_block_size(topk_ids: torch.Tensor, block_size: int,
                          num_experts: int):
    """Reference of vllm's moe_align_block_size: sort the flattened topk ids by
    expert, pad each expert's run up to a multiple of block_size with the
    sentinel id `topk_ids.numel()`, and report the expert of each block.
    """
    device = topk_ids.device
    numel = topk_ids.numel()
    max_num_tokens_padded = numel + num_experts * (block_size - 1)
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size

    sorted_ids = torch.full((max_num_tokens_padded, ), numel,
                            dtype=torch.int32, device=device)
    expert_ids = torch.zeros((max_num_m_blocks, ), dtype=torch.int32,
                             device=device)

    flat = topk_ids.flatten().to(torch.int64)
    counts = torch.bincount(flat, minlength=num_experts)
    padded = ((counts + block_size - 1) // block_size) * block_size
    offsets = torch.cumsum(padded, 0) - padded

    order = torch.argsort(flat, stable=True)
    sorted_expert = flat[order]
    within = torch.arange(flat.numel(), device=device)
    within = within - (torch.cumsum(counts, 0) - counts)[sorted_expert]
    sorted_ids[offsets[sorted_expert] + within] = order.to(torch.int32)

    block_expert = torch.repeat_interleave(
        torch.arange(num_experts, device=device, dtype=torch.int32),
        padded // block_size)
    expert_ids[:block_expert.numel()] = block_expert

    num_tokens_post_pad = torch.tensor([int(padded.sum().item())],
                                       dtype=torch.int32, device=device)
    return sorted_ids, expert_ids, num_tokens_post_pad


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    w = workload
    dtype = w.dtype

    # For the w2 (down-projection) call of fused_experts_impl the top_k
    # expansion has already been folded into M by silu_and_mul, so the GEMM
    # sees top_k == 1 with m * topk activation rows and applies the routed
    # weight; for the w1 (up/gate) call it sees top_k == topk with m rows.
    gemm_top_k = 1 if w.is_down else w.topk
    a_rows = w.m * w.topk if w.is_down else w.m
    mul_routed_weight = w.is_down
    num_valid_tokens = w.m * w.topk

    a = torch.randn((a_rows, w.k), device=device, dtype=dtype) / 10

    qweight, scales, qzeros = _make_int4_expert_weights(
        w.e, w.n, w.k, w.group_size, w.has_zp, dtype, device)

    score = torch.randn((w.m, w.e), device=device, dtype=dtype)
    topk_weights, topk_ids = torch.topk(torch.softmax(score.float(), dim=-1),
                                        w.topk, dim=-1)
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()

    # --- launch configuration of the CUDA path: BLOCK_SIZE_M = min(16, M),
    #     BLOCK_SIZE_N / BLOCK_SIZE_K from the wna16 cuda block heuristic
    #     (which receives num_experts = B.shape[1], i.e. size_n).
    #     fused_experts_impl calls get_config_func(M) once per layer with the
    #     original token count and reuses that one config (and the single
    #     moe_align_block_size output derived from it) for both the w1 and the
    #     w2 GEMM, so BLOCK_SIZE_M comes from w.m -- never from the top_k
    #     expanded row count of the down-projection.
    block_size_m = min(16, w.m)
    block_size_n, block_size_k = _get_moe_wna16_cuda_block_config(
        num_valid_tokens=num_valid_tokens, size_k=w.k, size_n=w.n,
        num_experts=w.n, group_size=w.group_size, real_top_k=w.topk,
        block_size_m=block_size_m)

    # --- launch configuration of the Triton path: the default MoE config for
    #     a layer of m tokens and e experts.
    tri_block_size_m, tri_block_size_n, tri_block_size_k = (
        _get_triton_default_config(w.m, w.e))

    # Each path aligns the tokens with its own BLOCK_SIZE_M, exactly as
    # fused_experts_impl does before calling invoke_fused_moe_kernel.
    sorted_token_ids, expert_ids, num_tokens_post_padded = (
        _moe_align_block_size(topk_ids, block_size_m, w.e))
    tri_sorted_token_ids, tri_expert_ids, tri_num_tokens_post_padded = (
        _moe_align_block_size(topk_ids, tri_block_size_m, w.e))

    # The (M, top_k, N) intermediate cache fused_experts_impl allocates once
    # per layer and hands to invoke_fused_moe_kernel as C: neither the CUDA nor
    # the Triton branch of invoke_fused_moe_kernel allocates or zeroes it, so it
    # is built here rather than inside either timed call.  It is zeroed because
    # the CUDA kernel atomicAdds its partial K-block results into C.
    #
    # Each impl gets its own buffer: the driver invokes source_impl and
    # optimized_impl on the *same* inputs dict within a correctness trial, so a
    # single shared C would have the accumulating CUDA kernel add on top of the
    # Triton result and be compared against a reference it had overwritten.
    # The driver regenerates the inputs for every timed iteration, so both
    # buffers arrive freshly zeroed each call.
    out_shape = (w.m, w.topk, w.n)
    output = torch.zeros(out_shape, device=device, dtype=dtype)
    tri_output = torch.zeros(out_shape, device=device, dtype=dtype)

    return {
        "output": output,
        "tri_output": tri_output,
        "a": a,
        "qweight": qweight,
        "scales": scales,
        "qzeros": qzeros,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "sorted_token_ids": sorted_token_ids,
        "expert_ids": expert_ids,
        "num_tokens_post_padded": num_tokens_post_padded,
        "tri_sorted_token_ids": tri_sorted_token_ids,
        "tri_expert_ids": tri_expert_ids,
        "tri_num_tokens_post_padded": tri_num_tokens_post_padded,
        "top_k": gemm_top_k,
        "group_size": w.group_size,
        "mul_routed_weight": mul_routed_weight,
        "block_size_m": block_size_m,
        "block_size_n": block_size_n,
        "block_size_k": block_size_k,
        "tri_block_size_m": tri_block_size_m,
        "tri_block_size_n": tri_block_size_n,
        "tri_block_size_k": tri_block_size_k,
    }
