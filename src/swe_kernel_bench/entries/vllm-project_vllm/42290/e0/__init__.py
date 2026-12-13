"""Fused MoE-LoRA: one-shot single-launch Triton kernel vs the legacy
two-kernel shrink/expand pair that materialises the rank-dim intermediate
in HBM (vllm-project/vllm PR #42290)."""
