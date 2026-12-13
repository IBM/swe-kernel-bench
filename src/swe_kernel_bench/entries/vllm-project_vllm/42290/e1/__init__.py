"""MoE-LoRA small-batch (decode) fused Triton kernel from vLLM PR #42290.

source: the pre-PR two-kernel Triton path — `_fused_moe_lora_shrink` followed by
`_fused_moe_lora_expand`, both templated on `_fused_moe_lora_kernel`, with the
rank-dimension intermediate materialised in HBM between the launches.

target: the PR's persistent `_fused_moe_lora_small_batch_kernel`. Each program
owns one (token-expert pair x slice x n_chunk) work item, computes the shrink as
a `tl.sum` reduction GEMV into a BLOCK_R rank vector held in registers, and
reuses that vector across `n_tiles_per_program` consecutive output-N tiles. A
stride loop drains leftover work items so the grid stays near 2*SM_count, and
the chunk-size arguments are runtime ints rather than constexpr so a single
compiled binary serves every batch size.
"""
