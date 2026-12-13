"""Block-wise W8A8 FP8 GEMM.

Matrix multiplication of an fp8 activation matrix A [M, K] whose scales are
per-token-group (As, shape [M, K/block_k]) with an fp8 weight matrix B [N, K]
whose scales are per-[block_n, block_k] block (Bs, shape [N/block_n, K/block_k]).
The scales are applied per K-block during accumulation.

BEFORE: tiled native-PyTorch reference that upcasts both operands to fp32 and
loops over (n_tiles, k_tiles) calling ``torch.matmul``.
AFTER: a single fused Triton kernel that keeps the operands in fp8 and folds the
block scales into the fp32 accumulator inside the K loop.
"""
