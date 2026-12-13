"""Ngram embedding token-table update: general per-request CUDA kernel vs decode fast path.

The token table holds, for each running request, the tokens seen so far in a row of
``[max_running_reqs, max_context_len]``. During decode every request contributes exactly one
newly decoded token, which must be written at ``(row_indices[i], column_starts[i])``.

The baseline is the general CUDA kernel, driven with ``req_lens == 1`` and no ignore tokens: it
launches one 256-thread block per request, each block recomputing that request's start offset by
summing all preceding request lengths, then stride-looping over its (single-element) range and
scanning the ignore-token list. The optimized side is a flat grid-stride loop with one thread per
request.
"""
