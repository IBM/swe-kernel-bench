"""RoPE with position ids: parallelism over (token, head) pairs.

Applies Llama-3.1-style rotary positional embeddings to q/k tensors indexed by an
explicit ``pos_ids`` array, as a hand-written CUDA kernel.
"""
