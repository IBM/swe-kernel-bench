"""Packing of a padded/aligned ragged tensor back into its compact layout.

Benchmark entry for flashinfer-ai/flashinfer PR #1025: a Triton kernel that gathers
each row of a padded ragged tensor from its aligned start offset back into the
packed layout, dropping the alignment padding.
"""
