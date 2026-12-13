"""BGMV shrink kernel: batched per-sequence indexed matvec over a stacked LoRA
weight tensor (`[B, H] x W[indicies[b], layer_idx] -> [B, r]`), from vLLM's
vendored punica kernels.
"""
