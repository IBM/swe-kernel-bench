"""Fused gated RMSNorm for Mamba2 (vllm-project/vllm PR #20839).

BEFORE: PyTorch SiLU gating materialized into a temporary tensor, followed by
vLLM's CUDA ``rms_norm`` custom op (multiple passes over the row).
AFTER:  a single Triton kernel that loads x and the gate z, applies the SiLU
gate in fp32, computes the sum of squares / rstd, and writes ``x_hat * w`` in
one pass over the row.
"""
