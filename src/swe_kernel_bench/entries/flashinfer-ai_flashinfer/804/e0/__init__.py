"""Benchmark entry for the memory-efficient fused DeepSeek MLA paged-attention kernel.

BEFORE: the MLA paged-decode kernel that splits the 512-wide head dimension across
gridDim.y, so multiple blocks redundantly recompute Q*K and cannot share KV via
shared memory.

AFTER: a single CTA of two 4-warp warp groups computes the whole head dimension --
each warp group takes half of CTA_TILE_KV for QK, broadcasts its logits through
shared memory, then takes half of the 512-wide head dimension for PV.
"""
