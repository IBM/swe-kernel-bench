"""Fused MoE router top-k with sigmoid scoring.

BEFORE: PyTorch composition ``torch.sigmoid(gating_output.float())`` followed by
``torch.topk`` (plus optional renormalize).
AFTER: the fused CUDA ``topkGating<..., SCORING_SIGMOID>`` kernel (with the
``moeSigmoid`` + ``moeTopK`` workspace fallback for non-power-of-2 expert counts)
exposed as ``topk_sigmoid``.
"""
