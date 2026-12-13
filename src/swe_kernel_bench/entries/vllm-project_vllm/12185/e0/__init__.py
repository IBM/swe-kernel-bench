"""Fused MoE grouped GEMM for GPTQ/AWQ (int4/int8) quantized experts.

BEFORE: the Marlin MoE path (`fused_marlin_moe` / `marlin_gemm_moe`), which
launches at least one hand-written CUDA GEMM kernel per expert.

AFTER: the `fused_moe_kernel_gptq_awq` Triton kernel, which fuses group-wise
int4/int8 weight dequantization into the grouped GEMM's K-loop so that all
experts are computed by a single kernel launch.
"""
