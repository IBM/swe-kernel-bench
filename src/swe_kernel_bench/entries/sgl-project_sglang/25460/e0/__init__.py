"""BF16 -> FP8 e4m3 elementwise quantize over strided last-dim slice views.

MLA prefill quantizes V and the KV latent to FP8 before the FMHA kernel. V
reaches the quantize as a last-dim slice of a packed ``kv`` buffer (i.e.
``kv[..., qk_nope_head_dim:]``), so a plain elementwise cast must first
materialize a contiguous copy. This entry compares that eager cast against a
stride-aware Triton quantize that reads rows through the caller's
``stride(-2)``.
"""
