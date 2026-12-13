"""DeepSeek-V3.2 MLA indexer uniform-decode metadata preparation.

Expands per-request decode metadata (``seq_lens``, ``block_table``,
``decode_lens``) into flattened per-token entries for the indexer decode
kernels, in the case where every decode request has the same decode length.

- ``source.py``: chain of eager PyTorch ops (two ``repeat_interleave`` calls
  plus elementwise adds and tail fills).
- ``target.py``: single fused Triton kernel over ``num_decodes *
  max_decode_len`` programs.

Both write their results in place into pre-allocated persistent buffers and
return views into them, exactly as the metadata builder does; each side is given
its own identically shaped buffer set so the two results do not alias.
"""
