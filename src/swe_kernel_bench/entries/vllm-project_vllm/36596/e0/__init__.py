"""Qwen3Next GDN non-speculative uniform decode (T=1) gated delta-rule step.

BEFORE: split/rearrange the packed ``mixed_qkv`` projection buffer into
contiguous q/k/v tensors, then run the fused sigmoid-gating delta-rule update
Triton kernel over them and copy the result into the output buffer.

AFTER: a single Triton kernel that reads the packed ``mixed_qkv`` buffer
directly via pointer arithmetic and fuses the gating, the QK L2-norm, the
single-step gated delta-rule state update, the in-place SSM state writeback and
the output store.
"""
