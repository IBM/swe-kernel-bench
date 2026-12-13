"""Per-group ("jagged") rowwise float8 quantization of a row-major 2D tensor.

Given a row-major 2D high precision tensor and a 1D ``offsets`` tensor giving the
end column index of each group, compute rowwise amax / float8 scales for every
(row, group) pair, apply them and write the saturated float8 output in row-major
layout together with the flattened per-group rowwise scales.
"""
