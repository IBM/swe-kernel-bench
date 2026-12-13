"""Masked per-128x128-block partial amax of a sharded master weight.

BEFORE: PyTorch reference that scatters the local shard into the (h, w) logical
weight with a validity mask and reduces |x| over each 128x128 tile.
AFTER:  the CUDA kernel `fp8_block_scaling_compute_partial_amax_kernel` (one
256-thread block per tile, warp shuffle + shared-memory reduction) that writes
through amax_stride_h / amax_stride_w into a slice of a packed amax buffer.
"""
