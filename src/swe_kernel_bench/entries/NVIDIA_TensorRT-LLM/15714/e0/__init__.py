"""Unswizzled MXFP4 weight dequantization.

Dequantizes a packed MXFP4 weight tensor of shape (n, k/2) -- two e2m1 codes per
byte -- into (n, k) float32, applying a per-group e8m0 block scale of shape
(n, k/group_size).
"""
