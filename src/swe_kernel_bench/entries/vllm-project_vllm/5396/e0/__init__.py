"""Per-tensor FP8 (e4m3) quantization kernel: scalar grid-stride loop vs.
vectorized 4-element load/store with inverted scale and 4x unrolling."""
