"""AWQ INT4 weight dequantization CUDA kernel (sglang PR #4104).

BEFORE: the vLLM `dequantize_weights` kernel, which stages each thread's eight
dequantized halves through a local `half B_shared[32 * (128 + 8)]` buffer and
then copies them to the output one element at a time in a trailing `for` loop
(8x8 thread blocks, `__launch_bounds__(64)`).

AFTER: the sgl-kernel `dequantize_weights` kernel, which keeps the identical
lop3/sub/fma INT4->fp16x2 bit trick but drops the staging buffer and the copy
loop, storing the packed `uint4` (8 halves) straight to the output with a single
128-bit vector store (16x16 thread blocks, `__launch_bounds__(256)`).
"""
