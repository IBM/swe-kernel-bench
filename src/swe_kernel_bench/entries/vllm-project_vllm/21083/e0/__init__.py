"""Per-token-group FP8 (e4m3) quantization of a 2-D activation tensor.

Each contiguous group of `group_size` elements along the last dimension is
reduced to an absmax, that absmax is turned into a float32 scale, and the group
is written out as float8_e4m3fn. Scales are produced in row-major layout with
shape (num_tokens, hidden_dim // group_size).
"""
