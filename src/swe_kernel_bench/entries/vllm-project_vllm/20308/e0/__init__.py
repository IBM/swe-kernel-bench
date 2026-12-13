"""vLLM PR #20308: skip fully causally-masked KV tiles in the unified Triton
attention 2D (prefill+decode) kernel by bounding the KV tile loop with the
longest sequence prefix spanned by the current query block."""
