"""KV-canary scatter of a flat per-request token-id sequence into a ReqToTokenPool.

Source: the plain-PyTorch per-request loop reference that slices the flat int64 input
one request at a time and assigns it into the 2-D int32 pool rows.

Target: a Triton kernel that scatters the whole flat sequence in one launch, locating
each token's owning request with an in-register ``[TOKEN_BLOCK, BATCH_BLOCK]``
outer-product count of ``offsets <= tid``.

From sgl-project/sglang PR #26818.
"""
