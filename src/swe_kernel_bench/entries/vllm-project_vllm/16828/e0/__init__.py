"""Unified varlen paged-attention Triton kernel benchmark.

BEFORE: the two-kernel chunked-prefill + paged-decode Triton path
(`context_attention_fwd` for rows with query_len > 1, `kernel_paged_attention_2d`
for the decode rows).

AFTER: a single Triton varlen paged-attention kernel that handles arbitrary
query lengths in one launch, packing GQA query heads along the query dimension
so that the QK and PV products run on tensor cores.
"""
