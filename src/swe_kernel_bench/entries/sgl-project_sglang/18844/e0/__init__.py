"""In-place RoPE (rotary position embedding) over q/k, applied with a cos/sin cache.

The BEFORE path is the vendored FlashInfer ``BatchQKApplyRotaryPosIdsCosSinCache``
token-parallel / head-parallel kernel pair.  The AFTER path is a persistent,
grid-strided kernel over the flattened (token x (q_heads + k_heads)) work space.
"""
