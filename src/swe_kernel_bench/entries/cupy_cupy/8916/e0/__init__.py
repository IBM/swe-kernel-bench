"""Bounding-box coordinate kernel for ``cupyx.scipy.ndimage.find_objects``.

The benchmark compares the naive one-pixel-per-thread atomic ElementwiseKernel
against the batched variant that walks a strip of sequential pixels per thread,
accumulates per-label min/max in registers, and only then flushes the result to
global memory with ``atomicMin``/``atomicMax``.
"""
