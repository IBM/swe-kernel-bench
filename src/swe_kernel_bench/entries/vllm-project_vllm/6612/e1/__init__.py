"""AWQ-packed int4/int8 weight matrix repacking into Marlin tile layout.

The BEFORE path performs the layout conversion on the host with NumPy tensor
shuffles (unpack the AWQ columns, undo the nibble interleaving, permute into
16x64 Marlin tiles, re-pack to int32).  The AFTER path is a single CUDA kernel
that streams the AWQ matrix through shared memory with double-buffered
``cp.async`` stages and emits tensor-core-ordered packed words directly.
"""
