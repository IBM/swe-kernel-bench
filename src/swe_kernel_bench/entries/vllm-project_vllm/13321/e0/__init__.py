"""Fused MoE weight-only-quantized (INT4 weights / fp16-bf16 activations) grouped GEMM.

BEFORE: the hand-written Triton `fused_moe_kernel_gptq_awq` grouped GEMM that
vLLM dispatched for `use_int4_w4a16` MoE layers.

AFTER: the CUDA `moe_wna16_gemm_kernel` that dequantizes packed uint32 weights
with lop3/prmt tricks, stages the activation tile into shared memory in the
dequantized-weight order, and atomicAdds partial results over a 3D grid.
"""
