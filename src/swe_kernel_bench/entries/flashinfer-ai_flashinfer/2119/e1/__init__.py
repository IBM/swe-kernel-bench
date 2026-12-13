"""Top-k probability renormalization on GPU.

Keeps the k largest probabilities of every row of a ``[batch_size, vocab_size]``
probability matrix, zeroes the rest, and rescales the survivors so each row sums
to one.

``source.py`` holds the single-CTA-per-row kernel that narrows a pivot interval by
repeatedly re-scanning the vocabulary from global memory; ``target.py`` holds the
8-bit radix multi-CTA select that caches the row chunk in shared memory and
accumulates the top-k sum through a global row state.
"""
