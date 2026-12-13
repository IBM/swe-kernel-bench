"""FP8 block-scaling partial cast of a sharded master weight into a 2D-block-scaled FP8 buffer.

A contiguous 1D shard ``[start_offset, start_offset + len)`` of a logically (h, w) fp32/bf16
master weight is multiplied by the per-128x128-block scale and cast to FP8 (E4M3/E5M2).
"""
