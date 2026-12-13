"""Fused scatter of packed varlen attention output back to a dense padded layout.

The varlen mask path of a joint self-attention layer packs Q/K/V at valid mask
positions, runs a variable-length FlashAttention call, and then has to place the
packed ``[total_valid, H, D]`` result back into a dense ``[B, S, H, D]`` tensor
whose masked rows are zero.

BEFORE: two PyTorch launches -- ``torch.zeros`` to allocate and zero the dense
output, then ``index_copy_`` to write the valid rows into it.

AFTER: one Triton launch over the padded rows that reads a per-row scatter index
table (pack index, or ``-1`` for a masked row) and either copies the packed row
or writes zeros, fusing the zero-fill and the scatter into a single pass.
"""
