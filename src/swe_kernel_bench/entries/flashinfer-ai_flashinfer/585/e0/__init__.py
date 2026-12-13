"""RoPE with precomputed fp32 cos/sin cache: eager PyTorch gather + rotate_half
reference versus the fused CUDA kernel that gathers cos/sin rows by position id
and rotates every q and k head of a token in a single pass."""
