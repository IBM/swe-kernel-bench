"""BGMV MoE LoRA-B expand kernel (flashinfer PR #3249).

Benchmarks the memory-bound multi-LoRA MoE expand projection: for each
(token, expert) pair, the LoRA-B projection of the shrink output is scaled by
the MoE routing weight and accumulated across the top_k experts into an fp32
output buffer.
"""
