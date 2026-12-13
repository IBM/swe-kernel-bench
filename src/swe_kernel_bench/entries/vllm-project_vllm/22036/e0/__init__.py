"""reshape_and_cache_flash: writing key/value rows into a paged KV-cache via slot_mapping.

Compares a scalar grid-stride copy kernel against a vectorized/aligned copy kernel
that additionally uses a warp-per-head schedule for strided (HND) cache layouts.
"""
