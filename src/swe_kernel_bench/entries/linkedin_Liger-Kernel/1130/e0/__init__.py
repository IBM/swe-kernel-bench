"""KL divergence backward: Triton kernel plus PyTorch scaling epilogue versus a
fused Triton kernel that applies grad_output scaling and reduction normalization
inside its persistent 2D-tiled loop.
"""
