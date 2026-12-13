"""FusedMoE LoRA shrink+expand grouped GEMM (vllm-project/vllm PR #21229).

BEFORE: per-token PyTorch gather-and-matmul reference over the top_k experts.
AFTER:  the `_fused_moe_lora_kernel` Triton block-sparse grouped GEMM launched
        twice (shrink then expand) over a 3D grid of (M*N tiles, slice, lora).
"""
