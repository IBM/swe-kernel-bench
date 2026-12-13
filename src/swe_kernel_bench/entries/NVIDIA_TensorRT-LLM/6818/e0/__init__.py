"""MoE default routing (softmax -> top-K) for the TensorRT-LLM PyTorch backend.

BEFORE: the PyTorch `softmax` + `torch.topk` + int32 cast composition used by
`DefaultMoeRoutingMethod.apply`.
AFTER: a single fused CUDA kernel, one warp per token, that keeps all router
logits in registers, performs a warp-wide softmax over the experts and then a
packed value+index warp top-K reduction, emitting topk_indices/topk_values.
"""
