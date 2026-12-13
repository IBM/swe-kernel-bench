"""RMS norm variance accumulation: scalar strided read vs 128-bit vectorized read.

Extracted from vllm-project/vllm PR #26234, which rewrote the sum-of-squares
loop of the ``rms_norm_kernel`` CUDA kernel (csrc/layernorm_kernels.cu) to read
the input row through ``vectorize_read_with_alignment<8>``.
"""
