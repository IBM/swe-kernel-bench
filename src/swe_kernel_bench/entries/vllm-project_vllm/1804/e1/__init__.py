"""Batched gather-matvec (BGMV) expand stage for multi-LoRA batches.

Applies a per-sequence LoRA "B" / up-projection: for each row i of a batch, pick the
weight matrix selected by ``indicies[i]`` out of a stacked ``[num_loras, num_layers, H, R]``
tensor and accumulate ``x[i] @ W.T * scale`` into ``y[i]``.

Contains the BEFORE (per-sequence PyTorch reference loop) and AFTER (fused CUDA
gather-matvec kernel) implementations plus the workload definitions.
"""
