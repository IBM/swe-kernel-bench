"""In-place resolution of future token IDs.

For each element of ``input_ids`` that is negative, replace it with
``future_token_ids_map[-value]``; leave non-negative elements unchanged.

``source.py`` holds the eager-PyTorch gather+where sequence, ``target.py`` the
single-pass elementwise CUDA kernel.
"""
