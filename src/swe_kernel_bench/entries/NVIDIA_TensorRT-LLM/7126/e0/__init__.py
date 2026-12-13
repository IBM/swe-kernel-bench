"""Per-token FP4 global scale calculation: globalScale = 448*6 / max(|x|) over the hidden dim.

BEFORE: composed-ATen reduction (abs -> max over last dim -> to(float32) -> divide).
AFTER:  a fused CUDA kernel doing the per-token abs-max reduction with float4 vectorized
loads and a block-level max reduction, with an optional per-batch token-count mask.
"""
