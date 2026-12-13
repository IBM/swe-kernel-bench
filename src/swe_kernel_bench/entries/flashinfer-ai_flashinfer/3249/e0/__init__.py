"""BGMV MoE LoRA-A shrink projection: PyTorch per-pair reference vs fused CUDA kernel.

For each (token, expert) routing pair, the shrink step projects the token's
activations through the LoRA-A matrix of the adapter assigned to that token:

    y[slice, pair, 0:rank] += x[token] @ lora_a[lora_id, expert].T

The adapter is chosen per token via ``lora_indices`` and the (slice, expert)
weight base address is looked up in a pointer table, so arbitrary
(token, expert, lora_id) routing is handled without sorting tokens by group.
"""
