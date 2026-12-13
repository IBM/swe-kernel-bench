"""mHC fused log-space Sinkhorn-Knopp normalization (NVIDIA/TransformerEngine PR #2790).

BEFORE: a Python loop of `iters` iterations, each issuing two `torch.logsumexp`
calls over an (s, b, n, n) tensor, with autograd handling the backward pass.

AFTER: a single Triton kernel that runs all Sinkhorn iterations for a batch of
(n, n) matrices with the dual potentials f/g held in registers, plus a matching
fused backward kernel (with an optional recompute-the-history memory saving mode).
"""
