"""Promotion of accepted draft-step mamba recurrent states into the unified C++ pool.

Copies each generation request's accepted draft-step SSM/conv state from the dense
per-request intermediate buffer into a dtype-reinterpreted, strided view of the
recurrent-state pool (the pool interleaves ``ssm_bytes | conv_bytes`` per block, so
the block dimension of the view is non-contiguous).
"""
