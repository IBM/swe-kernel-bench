"""Top-k selection over the last dimension of MoE router logits (batchSize x inputLength).

Compares the AIR stable radix top-k path that `invokeTopkLastDim` used unconditionally
against the warp-per-row reduction kernel added for inputLength <= 128, k <= 8, largest.
"""
