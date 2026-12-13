"""GroupNorm-SiLU chunked apply stage (normalize + affine + SiLU) for large 5D
activations, as used by the HunyuanVideo VAE decode path.

The benchmark times the apply stage of the chunked GroupNorm-SiLU pipeline: the
per-(batch, group) mean/rstd statistics are precomputed and given as input, and
the measured kernel reads the input, normalizes with those statistics, applies
the per-channel affine transform, and writes the SiLU activation.
"""
