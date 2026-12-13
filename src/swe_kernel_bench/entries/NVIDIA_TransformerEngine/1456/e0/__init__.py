"""Fused online-softmax cross-entropy forward (loss + in-place input gradient).

Compares an eager PyTorch ``torch.nn.CrossEntropyLoss`` forward/backward against a
two-pass Triton implementation that streams the per-row max/sum over the vocab
dimension and writes the input gradient during the forward pass.
"""
