"""Backward symmetric starting conditions of ``symiirorder2`` (CuPy PR #7526).

The pre-PR path evaluated the Python helper ``_compute_symiirorder2_bwd_hs``
over the full position array and paired neighbouring terms with
``expand_dims``/``broadcast_to``/``ravel``/``r_``/``reshape``/``sum(-1)``
(``c_`` for the y1 case).  The PR replaces that elementwise/reshape graph with
a single CUDA kernel (``compute_symiirorder2_bwd_sc<T>``) in which one thread
evaluates the device helper twice, at ``idx + l_off`` and ``idx + r_off``, sums
the two and writes the convergence predicate.
"""
