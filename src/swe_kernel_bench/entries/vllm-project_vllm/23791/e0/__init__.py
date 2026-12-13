"""Fused CP concat-and-cache MLA kernel extraction.

BEFORE: two ``index_select`` gathers materializing ``kv_c``/``k_pe`` rows selected by
``cp_local_token_select_indices``, followed by the existing CUDA
``concat_and_cache_mla_kernel`` that writes the concatenated latent KV into the paged
MLA kv-cache.

AFTER: a single CUDA kernel that performs the row gather inline
(``token_idx = cp_local_token_select_indices[blockIdx.x]``) while writing directly into
the paged kv-cache, removing both intermediate gathered buffers.
"""
