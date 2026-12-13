"""Packing (unpad) of Q/K/V at valid mask positions for a varlen attention path.

Gathers Q, K and V from dense ``[B, S, H, D]`` tensors at the flat ``indices`` of
valid (unmasked) tokens into packed ``[total_valid, H, D]`` tensors.
"""
