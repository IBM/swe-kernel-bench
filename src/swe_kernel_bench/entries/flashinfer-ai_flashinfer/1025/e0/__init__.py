"""Ragged-tensor row padding to a multiple of ``multiple_of`` (Blackwell attention alignment).

Contains the per-row PyTorch slicing baseline (``source.py``) and the Triton
row-per-program padding kernel plus its padded-indptr computation (``target.py``).
"""
