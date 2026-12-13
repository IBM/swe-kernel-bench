# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

# Workloads for the small-batch / decode MoE-LoRA regime.
#
# Every workload traces to the PR, and to one of two places in it:
#
# (a) tests/lora/test_fused_moe_lora_kernel.py
#     ::test_fused_moe_lora_kernel_naive_block_assignment
#     parametrization: num_tokens in {1,2,4,8}, top_k_num in {1,2},
#     num_experts in {64,128}, max_loras in {4,8}, N=1408, K=2048,
#     max_lora_rank in {16,32}, num_slices in {1,2}, block_size=16.
#     These are the only combinations the PR itself exercises for the
#     naive (sorted_token_ids is None) path, and the test drives the legacy
#     two-kernel baseline through use_fused_moe_lora_kernel_naive with
#     BLOCK_SIZE_N=32, BLOCK_SIZE_K=64, GROUP_SIZE_M=1, warps=4, stages=3,
#     SPLIT_K=1 -- so the test-derived workloads carry that config.
#
# (b) benchmarks/kernels/benchmark_fused_moe_lora_one_shot.py: the model
#     *dimensions* only -- MODEL_PRESETS (mixtral / qwen3moe / glm5_1, each
#     block_size_m=64, max_loras=4, num_slices=2) crossed with its
#     M_RANGE = [16, 64, 256, 1024, 4096, 16384] and
#     RANK_RANGE = [8, 16, 32, 64].
#     NOTE on provenance: that benchmark script always builds sorted_token_ids
#     (its _make_inputs calls moe_lora_align_block_size unconditionally and
#     _run_one_shot passes the result), so as written none of its points reach
#     the kernel extracted here -- _fused_moe_lora routes to the small-batch
#     kernel only when `sorted_token_ids is None`. The dimensions below are
#     therefore *adapted* from that benchmark grid into the naive /
#     decode input form the PR's own test exercises (sorted_token_ids=None,
#     expert_ids = topk_ids.reshape(-1)); they are not a claim that the
#     original benchmark dispatches them to this kernel.
#     Of that grid only the (M, rank) points satisfying the small-batch
#     dispatch gate `max_lora_rank <= 64 and M_pairs * max_lora_rank <= 1024`
#     (M_pairs = M * top_k) are used, so no shape the kernel would never see
#     is benchmarked:
#         mixtral  (top_k=2): M=16 rank in {8,16,32};  M=64 rank=8
#         qwen3moe (top_k=8): M=16 rank=8
#         glm5_1   (top_k=8): M=16 rank=8
#     All six are included below and no M or rank outside the grid is
#     invented. The presets set block_size_m=64, and the benchmark's own
#     two_kernel provider launches the legacy path with BLOCK_SIZE_N=64,
#     BLOCK_SIZE_K=32, GROUP_SIZE_M=8, warps=4, stages=3, SPLIT_K=1 and
#     neither USE_TMA nor USE_GDC -- so the model workloads carry that
#     config, not the test's.
#
# Tensor *values* follow the PR's correctness test (torch.rand); see the
# comment in generate_inputs and the note in extraction_sources.yaml.

from dataclasses import dataclass

import torch

# Legacy two-kernel launch configs, as the PR drives them.
#
# tests/lora/test_fused_moe_lora_kernel.py::use_fused_moe_lora_kernel_naive
TEST_LEGACY_CONFIG = dict(
    block_size_n=32, block_size_k=64, group_size_m=1, num_warps=4, num_stages=3, split_k=1
)
# benchmarks/kernels/benchmark_fused_moe_lora_one_shot.py::_run_two_kernel
BENCH_LEGACY_CONFIG = dict(
    block_size_n=64, block_size_k=32, group_size_m=8, num_warps=4, num_stages=3, split_k=1
)


@dataclass
class Workload:
    name: str
    num_tokens: int
    top_k_num: int
    num_experts: int
    max_loras: int
    K: int
    N_per_slice: int
    max_lora_rank: int
    num_slices: int
    # BLOCK_SIZE_M the legacy two-kernel baseline is launched with: 16 for the
    # test-derived cases, 64 for the benchmark model presets.
    block_size_m: int
    # remaining legacy launch parameters (see the two dicts above)
    block_size_n: int
    block_size_k: int
    group_size_m: int
    num_warps: int
    num_stages: int
    split_k: int
    dtype: torch.dtype = torch.bfloat16


def _test_workload(name: str, **kw) -> "Workload":
    return _check(Workload(name, block_size_m=16, **TEST_LEGACY_CONFIG, **kw))


def _bench_workload(name: str, **kw) -> "Workload":
    return _check(Workload(name, block_size_m=64, **BENCH_LEGACY_CONFIG, **kw))


def _check(w: "Workload") -> "Workload":
    # production dispatch gate for the extracted kernel
    m_pairs = w.num_tokens * w.top_k_num
    assert w.max_lora_rank <= 64, w.name
    assert m_pairs * w.max_lora_rank <= 1024, (w.name, m_pairs * w.max_lora_rank)
    return w


FULL_WORKLOADS = [
    # ---- (a) test-derived combinations, verbatim from the parametrization ----
    _test_workload(
        "test_t8_k2_e64_l4_K2048_N1408_r16_s2",
        num_tokens=8,
        top_k_num=2,
        num_experts=64,
        max_loras=4,
        K=2048,
        N_per_slice=704,  # N=1408 split over num_slices=2
        max_lora_rank=16,
        num_slices=2,
    ),
    _test_workload(
        "test_t4_k2_e128_l8_K2048_N1408_r32_s2",
        num_tokens=4,
        top_k_num=2,
        num_experts=128,
        max_loras=8,
        K=2048,
        N_per_slice=704,
        max_lora_rank=32,
        num_slices=2,
    ),
    _test_workload(
        "test_t8_k1_e64_l4_K2048_N1408_r32_s1",
        num_tokens=8,
        top_k_num=1,
        num_experts=64,
        max_loras=4,
        K=2048,
        N_per_slice=1408,
        max_lora_rank=32,
        num_slices=1,
    ),
    _test_workload(
        "test_t1_k1_e64_l4_K2048_N1408_r16_s1",
        num_tokens=1,
        top_k_num=1,
        num_experts=64,
        max_loras=4,
        K=2048,
        N_per_slice=1408,
        max_lora_rank=16,
        num_slices=1,
    ),
    # ---- (b) benchmark model presets x M_RANGE x RANK_RANGE, restricted to
    #          the points that pass the small-batch dispatch gate ----
    # mixtral: K=4096, N_per_slice=7168, E=8, top_k=2, num_slices=2, loras=4
    _bench_workload(
        "mixtral_M16_r8",
        num_tokens=16,
        top_k_num=2,
        num_experts=8,
        max_loras=4,
        K=4096,
        N_per_slice=7168,
        max_lora_rank=8,
        num_slices=2,
    ),
    _bench_workload(
        "mixtral_M16_r16",
        num_tokens=16,
        top_k_num=2,
        num_experts=8,
        max_loras=4,
        K=4096,
        N_per_slice=7168,
        max_lora_rank=16,
        num_slices=2,
    ),
    _bench_workload(
        "mixtral_M16_r32",
        num_tokens=16,
        top_k_num=2,
        num_experts=8,
        max_loras=4,
        K=4096,
        N_per_slice=7168,
        max_lora_rank=32,
        num_slices=2,
    ),
    _bench_workload(
        "mixtral_M64_r8",
        num_tokens=64,
        top_k_num=2,
        num_experts=8,
        max_loras=4,
        K=4096,
        N_per_slice=7168,
        max_lora_rank=8,
        num_slices=2,
    ),
    # qwen3moe: K=2048, N_per_slice=1408, E=64, top_k=8, num_slices=2, loras=4
    _bench_workload(
        "qwen3moe_M16_r8",
        num_tokens=16,
        top_k_num=8,
        num_experts=64,
        max_loras=4,
        K=2048,
        N_per_slice=1408,
        max_lora_rank=8,
        num_slices=2,
    ),
    # glm5_1: K=6144, N_per_slice=2048, E=256, top_k=8, num_slices=2, loras=4
    _bench_workload(
        "glm5_1_M16_r8",
        num_tokens=16,
        top_k_num=8,
        num_experts=256,
        max_loras=4,
        K=6144,
        N_per_slice=2048,
        max_lora_rank=8,
        num_slices=2,
    ),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[0],   # test-derived, small
    FULL_WORKLOADS[8],   # qwen3moe_M16_r8, benchmark preset
]


def _assign_loras_to_tokens(num_tokens: int, num_sequences: int, max_loras: int):
    """Split `num_tokens` into `num_sequences` contiguous sequences; each
    sequence picks one LoRA id uniformly from [0, max_loras)."""
    tokens_per_seq = num_tokens // num_sequences
    remainder = num_tokens % num_sequences
    token_lora_mapping = torch.empty(num_tokens, dtype=torch.int32)
    start = 0
    for seq_idx in range(num_sequences):
        end = start + tokens_per_seq + (1 if seq_idx < remainder else 0)
        token_lora_mapping[start:end] = int(torch.randint(0, max_loras, (1,)).item())
        start = end
    return token_lora_mapping


def _assign_experts_to_tokens(num_tokens: int, num_experts: int, top_k_num: int):
    """Per token pick `top_k_num` distinct experts and normalized weights."""
    expert_indices = torch.empty((num_tokens, top_k_num), dtype=torch.int32)
    for i in range(num_tokens):
        expert_indices[i] = torch.randperm(num_experts)[:top_k_num].to(torch.int32)
    expert_weights = torch.rand((num_tokens, top_k_num), dtype=torch.float32)
    expert_weights = expert_weights / expert_weights.sum(dim=1, keepdim=True)
    return expert_indices, expert_weights


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    w = workload
    dtype = w.dtype

    topk_ids, topk_weights = _assign_experts_to_tokens(
        w.num_tokens, w.num_experts, w.top_k_num
    )
    num_sequences = max(1, min(w.num_tokens, 4))
    token_lora_mapping = _assign_loras_to_tokens(
        w.num_tokens, num_sequences, w.max_loras
    )
    lora_ids_cpu = torch.full((w.max_loras + 1,), -1, dtype=torch.int32)
    uniq = torch.unique(token_lora_mapping, sorted=True)
    lora_ids_cpu[: uniq.size(0)].copy_(uniq)

    # LoRA weights and hidden states: `torch.rand` in [0, 1), exactly as
    # tests/lora/test_fused_moe_lora_kernel.py builds them for the
    # naive_block_assignment correctness test. Note this is deliberately the
    # test's construction rather than the perf benchmark's
    # randn/sqrt(K) scaling: the benchmark's zero-mean weights make the
    # rank-dim and N-dim reductions cancel, leaving many output elements near
    # zero, where a single bf16 ulp of the largest element is a ~100%
    # relative error and no correct pair of kernels can agree. With
    # non-negative operands the reductions accumulate monotonically, every
    # output element is comparably large, and the comparison is
    # well-conditioned -- which is why the PR validates this path here.
    lora_a_stacked = [
        torch.rand(
            (w.max_loras, w.num_experts, w.max_lora_rank, w.K),
            dtype=dtype,
            device=device,
        )
        for _ in range(w.num_slices)
    ]
    lora_b_stacked = [
        torch.rand(
            (w.max_loras, w.num_experts, w.N_per_slice, w.max_lora_rank),
            dtype=dtype,
            device=device,
        )
        for _ in range(w.num_slices)
    ]
    hidden_states = torch.rand((w.num_tokens, w.K), dtype=dtype, device=device)

    return {
        "hidden_states": hidden_states,
        "lora_a_stacked": lora_a_stacked,
        "lora_b_stacked": lora_b_stacked,
        "topk_weights": topk_weights.to(device=device, dtype=dtype),
        # naive_block_assignment: expert_ids is the flattened topk_ids and
        # sorted_token_ids / num_tokens_post_padded are absent.
        "expert_ids": topk_ids.reshape(-1).to(device),
        "token_lora_mapping": token_lora_mapping.to(device),
        "lora_ids": lora_ids_cpu.to(device),
        "adapter_enabled": torch.ones(
            w.max_loras + 1, dtype=torch.int32, device=device
        ),
        "num_active_loras": torch.tensor(
            [w.max_loras + 1], dtype=torch.int32, device="cpu"
        ),
        "max_lora_rank": w.max_lora_rank,
        "top_k_num": w.top_k_num,
        "num_slices": w.num_slices,
        # legacy two-kernel launch configuration; the fused target ignores
        # everything except block_size_m (which it does not use either).
        "block_size_m": w.block_size_m,
        "block_size_n": w.block_size_n,
        "block_size_k": w.block_size_k,
        "group_size_m": w.group_size_m,
        "num_warps": w.num_warps,
        "num_stages": w.num_stages,
        "split_k": w.split_k,
    }
