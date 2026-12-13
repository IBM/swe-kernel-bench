"""Fused causal Conv3D cat/pad for contiguous 5D NCTHW tensors.

Materializes ``F.pad(torch.cat([cache_x, x], dim=2), padding)`` in a single pass
over the flattened NCTHW output. The baseline is a scalar Triton kernel (one
element per lane); the optimized path is a native CUDA kernel that assigns each
thread a 16-byte vector of consecutive W elements and stores it as one ``uint4``.
"""
