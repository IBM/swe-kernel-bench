"""QKV preparation for FlashAttention: de-interleave and transpose the fused QKV
GEMM output from [s, b, n, 3*h] into three contiguous [b, s, n, h] tensors."""
