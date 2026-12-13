"""Per-token dynamic FP8 (E4M3) quantization warp kernel from sgl-kernel.

One warp quantizes one token (8 tokens per 256-thread CTA): pass 1 reduces the
token's absolute maximum to derive the scale, pass 2 rescales and writes the
FP8 values back. The two variants differ in how pass 2 obtains the token's
values.
"""
