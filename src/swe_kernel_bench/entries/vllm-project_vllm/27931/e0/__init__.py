"""RMS norm CUDA kernel: scalar normalize/write loop vs vectorized load/store.

Benchmark entry extracted from vllm-project/vllm PR #27931, which templates
``rms_norm_kernel`` on ``VEC_SIZE``, performs vectorized ``vec_n_t`` loads of
input/weight and vectorized stores to out, and picks the launch block size from
the hidden size and token count.
"""
