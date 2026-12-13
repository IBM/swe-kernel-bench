"""Hash-MoE top-k routing for DeepSeek-V4: unfused PyTorch score/gather/normalize
path versus a single fused Triton kernel that gathers each token's routed expert
ids, applies the sqrt-softplus score, normalizes the routed weights and appends
the fused shared-expert slots in one launch.
"""
