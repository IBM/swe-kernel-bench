"""GDN gated-delta-rule single-token (T=1) decode with BF16 hidden state.

BEFORE: 32x128 H-chunk decode kernel -- H staged through shared memory with
async (cp.async) chunk loads, persistent K in registers, cross-warp shared-memory
reductions, one CTA per (batch, value-head).

AFTER: ILP decode kernel -- H streamed directly from global memory into registers
with 8 V-rows in flight per thread group, warp-shuffle butterfly reductions, and a
tile_v of 32/64/128 V-rows per CTA chosen for occupancy.
"""
