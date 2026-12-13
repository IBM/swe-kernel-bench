"""Fused grouped dbias + dscales for grouped/MoE FC2 with per-token scaled bias.

Compares an unfused PyTorch formulation (per-group ``torch.split`` + weighted
``sum(dim=0)`` for dbias, plus a separate row-wise dot against the per-group
bias for dscales) against a single fused Triton kernel that produces both
reductions from the same loaded ``dy`` tile.
"""
