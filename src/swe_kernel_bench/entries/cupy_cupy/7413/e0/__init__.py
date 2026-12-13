"""2D Euclidean distance transform (Parallel Banding Algorithm+) from cupy/cupy#7413.

BEFORE: ``scipy.ndimage.distance_transform_edt`` on the host (the reference the PR
validates and benchmarks against).
AFTER: the raw CUDA PBA+ 2D kernel pipeline (``kernelFloodDown`` ... ``kernelColor``)
driven end-to-end.
"""
